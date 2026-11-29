from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import torch
from huggingface_hub import snapshot_download
from minisgl.core import Batch, Req
from minisgl.distributed import set_tp_info
from minisgl.scheduler.prefill import ChunkedReq
from minisgl.utils import init_logger
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from .config import EngineConfig
from .engine import ForwardOutput, _align_up_32
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)


class _MLXTokenCopy:
    def __init__(self, tokens: mx.array, out: torch.Tensor):
        self.tokens = tokens
        self.out = out

    def synchronize(self) -> None:
        values = self.tokens.tolist()
        self.out.copy_(torch.tensor(values, dtype=torch.int32))


class MLXEngine:
    def __init__(self, config: EngineConfig):
        if config.num_page_override is None or config.num_page_override <= 1:
            raise ValueError("MLX execution requires num_page_override > 1.")

        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        # The scheduler keeps its bookkeeping tensors (page table, token pool) on this device.
        self.device = torch.device("cpu")
        self.stream = None  # CUDA only
        self.graph_runner = None  # CUDA only
        self.tp_cpu_group = None  # no process group with TP=1
        self.dtype = config.dtype
        mx.random.seed(42)  # match the Torch engine's torch.manual_seed(42)

        # ======================= Model initialization ========================
        # The scheduler loads the tokenizer, so load only the model here.
        self.model, _ = load_model(_resolve_model_dir(config.model_path))
        self._request_caches: Dict[int, List[Any]] = {}  # uid -> per-layer KV caches
        self._last_tokens: Dict[int, mx.array] = {}  # uid -> last sampled token

        # ======================= Page table initialization ========================
        # MLX keeps the real KV in each request's prompt cache. These pages only drive
        # the scheduler's admission and page accounting.
        self.num_pages = config.num_page_override
        self.max_seq_len = min(config.max_seq_len, self.num_pages * config.page_size)
        self.page_table = torch.zeros(  # + 1 row to match the Torch engine's layout
            (config.max_running_req + 1, _align_up_32(self.max_seq_len)),
            dtype=torch.int32,
            device=self.device,
        )

        # The scheduler prepares sampling args with this, as with the Torch engine. Sampling
        # itself happens in MLX.
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        # args holds host tensors, so reading them does not sync with the device.
        temperatures = args.temperatures.tolist() if args.temperatures is not None else None
        top_ks = args.top_k.tolist() if args.top_k is not None else None
        top_ps = args.top_p.tolist() if args.top_p is not None else None
        sampled: List[mx.array] = []
        chunk_states: List[Any] = []
        for i, req in enumerate(batch.reqs):
            cache = self._get_cache(req)
            if batch.is_decode:
                tokens = self._last_tokens[req.uid].reshape(1, 1)
            else:
                ids = req.input_ids[req.cached_len : req.device_len].tolist()
                tokens = mx.array([ids], dtype=mx.int32)
            logits = self.model(tokens, cache=cache)
            if isinstance(req, ChunkedReq):
                # The scheduler drops this sample, so materialize only the new KV.
                # MLX then skips the unused LM head.
                chunk_states.extend(layer.state for layer in cache)
                sampled.append(mx.array(0, dtype=mx.uint32))
            else:
                if temperatures is None or temperatures[i] == 0.0:  # greedy
                    token = mx.argmax(logits[0, -1], axis=-1)
                else:
                    top_k = top_ks[i] if top_ks is not None else None
                    top_p = top_ps[i] if top_ps is not None else 1.0
                    token = _sample(logits[0, -1], temperatures[i], top_k, top_p)
                sampled.append(token)
                self._last_tokens[req.uid] = token
            req.complete_one()

        next_tokens = mx.stack(sampled)
        mx.async_eval(next_tokens, chunk_states)  # start computing; do not wait
        next_tokens_cpu = torch.empty(len(batch.reqs), dtype=torch.int32)
        return ForwardOutput(
            next_tokens_gpu=next_tokens_cpu,
            next_tokens_cpu=next_tokens_cpu,
            copy_done_event=_MLXTokenCopy(next_tokens, next_tokens_cpu),
        )

    def release_req(self, uid: int) -> None:
        self._request_caches.pop(uid, None)
        self._last_tokens.pop(uid, None)

    def shutdown(self) -> None:
        self._request_caches.clear()
        self._last_tokens.clear()

    def _get_cache(self, req: Req) -> List[Any]:
        cache = self._request_caches.get(req.uid)
        if cache is None:
            if req.cached_len != 0:
                raise RuntimeError(
                    f"Request {req.uid} starts with {req.cached_len} cached tokens, "
                    "but MLX has no KV for them."
                )
            cache = self._request_caches[req.uid] = make_prompt_cache(self.model)
        elif cache[0].offset != req.cached_len:
            raise RuntimeError(
                f"Request {req.uid} expects {req.cached_len} cached tokens, "
                f"but its MLX cache holds {cache[0].offset}."
            )
        return cache


def _sample(logits: mx.array, temperature: float, top_k: int | None, top_p: float) -> mx.array:
    """Sample one token in the Torch sampler's order: top-k, temperature, then top-p."""
    logits = logits.astype(mx.float32)
    if (top_k is None or top_k >= logits.size) and top_p >= 1.0:
        return mx.random.categorical(logits / temperature)

    order = mx.argsort(-logits)
    if top_k is not None and top_k < logits.size:
        order = order[:top_k]
    probs = mx.softmax(logits[order] / temperature)
    if top_p < 1.0:
        # Keep the first token that reaches the cutoff as well.
        probs = mx.where(mx.cumsum(probs) - probs >= top_p, 0.0, probs)
    return order[mx.random.categorical(mx.log(probs))]


def _resolve_model_dir(model_path: str) -> Path:
    if os.path.isdir(model_path):
        return Path(model_path)
    # load_model() reads config.json and the safetensors weights.
    return Path(snapshot_download(model_path, allow_patterns=["*.json", "*.safetensors"]))
