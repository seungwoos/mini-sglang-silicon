from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, cast

import mlx.core as mx
import torch
from huggingface_hub import snapshot_download
from minisgl.core import Batch, Req
from minisgl.distributed import set_tp_info
from minisgl.scheduler.prefill import ChunkedReq
from minisgl.utils import init_logger
from mlx_lm.models.cache import BatchKVCache, make_prompt_cache
from mlx_lm.utils import load_model

from .config import EngineConfig
from .engine import ForwardOutput, _align_up_32
from .mlx_sample import MLXSampler
from .sample import BatchSamplingArgs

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
        # Like the Torch LM head, compute logits only where they are needed: the last
        # position of each request. mlx-lm text models keep the transformer in `.model`
        # and either an `lm_head` or a tied input embedding.
        self._transformer: Any = self.model.model
        lm_head = getattr(self.model, "lm_head", None)
        self._lm_head: Any = (
            lm_head if lm_head is not None else self._transformer.embed_tokens.as_linear
        )
        self._request_caches: Dict[int, List[Any]] = {}  # uid -> per-layer KV caches
        self._last_tokens: Dict[int, mx.array] = {}  # uid -> last sampled token
        self._decode_cache: List[BatchKVCache] | None = None
        self._decode_uids: List[int] = []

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
        self.sampler = MLXSampler(config.model_config.vocab_size)

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        if batch.is_decode:
            # One forward for every running request: each row continues its own KV.
            uids = [req.uid for req in batch.reqs]
            self._update_decode_rows(uids)
            tokens = mx.stack([self._last_tokens[uid] for uid in self._decode_uids])
            hidden = self._transformer(tokens.reshape(-1, 1), cache=self._decode_cache)[:, -1]
            row_of = {uid: row for row, uid in enumerate(self._decode_uids)}
            hidden = hidden[mx.array([row_of[uid] for uid in uids])]  # cache rows -> batch order
        else:
            # Prompts differ in length, so run each request on its own and keep only its
            # last position, which is all the LM head needs.
            last = []
            for req in batch.reqs:
                cache = self._get_cache(req)
                ids = req.input_ids[req.cached_len : req.device_len].tolist()
                last.append(self._transformer(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1])
            hidden = mx.stack(last)

        # As in the Torch engine: logits [B, V] for every request, sampled at once. The
        # scheduler drops the samples of intermediate prefill chunks.
        next_tokens = self.sampler.sample(self._lm_head(hidden), args)
        for i, req in enumerate(batch.reqs):
            if not isinstance(req, ChunkedReq):
                self._last_tokens[req.uid] = next_tokens[i]
            req.complete_one()

        mx.async_eval(next_tokens)  # start computing; do not wait
        next_tokens_cpu = torch.empty(len(batch.reqs), dtype=torch.int32)
        copy_done_event = cast(torch.cuda.Event, _MLXTokenCopy(next_tokens, next_tokens_cpu))
        return ForwardOutput(
            next_tokens_gpu=next_tokens_cpu,
            next_tokens_cpu=next_tokens_cpu,
            copy_done_event=copy_done_event,
        )

    def release_req(self, uid: int) -> None:
        self._request_caches.pop(uid, None)
        self._last_tokens.pop(uid, None)
        if uid in self._decode_uids:
            self._update_decode_rows([u for u in self._decode_uids if u != uid])

    def shutdown(self) -> None:
        self._request_caches.clear()
        self._last_tokens.clear()
        self._decode_cache, self._decode_uids = None, []

    def _update_decode_rows(self, uids: List[int]) -> None:
        """Make the decode cache rows hold exactly these requests."""
        keep = [row for row, uid in enumerate(self._decode_uids) if uid in uids]
        if self._decode_cache is not None and len(keep) < len(self._decode_uids):
            if keep:
                for layer in self._decode_cache:
                    layer.filter(mx.array(keep))
            else:
                self._decode_cache = None
        new = [uid for uid in uids if uid not in self._decode_uids]
        if new:
            # A request joins with the KV its prefill left in its own cache.
            per_request = [self._request_caches[uid] for uid in new]
            joined = [BatchKVCache.merge(list(layers)) for layers in zip(*per_request)]
            if self._decode_cache is None:
                self._decode_cache = joined
            else:
                for layer, other in zip(self._decode_cache, joined):
                    layer.extend(other)
            for uid in new:
                del self._request_caches[uid]  # its KV now lives in the decode cache
        self._decode_uids = [self._decode_uids[row] for row in keep] + new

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


def _resolve_model_dir(model_path: str) -> Path:
    if os.path.isdir(model_path):
        return Path(model_path)
    # load_model() reads config.json and the safetensors weights.
    return Path(snapshot_download(model_path, allow_patterns=["*.json", "*.safetensors"]))
