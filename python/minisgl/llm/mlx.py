from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, List

import mlx.core as mx
from minisgl.core import SamplingParams
from mlx_lm import load
from mlx_lm.generate import BatchGenerator, generate_step, generation_stream
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler


class MLXLLM:
    """Offline MLX-LM generation for single or batched greedy requests.

    Strings are encoded without a chat template. Model weights keep their
    checkpoint dtype. Single requests can reuse an explicitly cached prefix.
    """

    def __init__(self, model_path: str, *, prefill_step_size: int = 2048):
        if prefill_step_size <= 0:
            raise ValueError("prefill_step_size must be positive")

        self._prefill_step_size = prefill_step_size
        self._prefix_cache: tuple[tuple[int, ...], List[Any]] | None = None
        self.model, self.tokenizer = load(model_path)

    def set_prefix_cache(self, prefix: str | List[int] | None) -> None:
        """Prepare one shared prefix for matching single requests, or clear it with None."""
        if prefix is None:
            self._prefix_cache = None
            return
        prefix_ids = self.tokenizer.encode(prefix) if isinstance(prefix, str) else list(prefix)
        if not prefix_ids:
            raise ValueError("The prefix must contain at least one token")

        # Leave a prompt token for the first logits, including on an exact match.
        cache_len = len(prefix_ids) - 1
        if cache_len == 0:
            self._prefix_cache = None
            return
        cache = make_prompt_cache(self.model)
        with mx.stream(generation_stream):
            for start in range(0, cache_len, self._prefill_step_size):
                end = min(cache_len, start + self._prefill_step_size)
                tokens = mx.array([prefix_ids[start:end]], dtype=mx.int32)
                self.model(tokens, cache=cache)
                mx.eval([layer.state for layer in cache])
        self._prefix_cache = (tuple(prefix_ids), cache)

    def generate(
        self,
        prompts: List[str] | List[List[int]],
        sampling_params: List[SamplingParams] | SamplingParams,
        *,
        on_first_token: Callable[[], None] | None = None,
        on_request_first_token: Callable[[int], None] | None = None,
    ) -> List[Dict[str, str | List[int]]]:
        """Generate results in prompt order.

        Call on_first_token once when the first output token is ready. Call
        on_request_first_token with the zero-based index of each prompt that yields a token.
        """
        if not prompts:
            raise ValueError("MLXLLM requires at least one prompt")
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        if len(sampling_params) != len(prompts):
            raise ValueError("Expected one SamplingParams per prompt")
        for params in sampling_params:
            if not params.is_greedy:
                raise ValueError("MLXLLM only supports greedy sampling")
            if params.max_tokens < 0:
                raise ValueError("max_tokens must be non-negative")

        input_ids = [
            self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
            for prompt in prompts
        ]
        if any(not ids for ids in input_ids):
            raise ValueError("The prompt must contain at least one token")

        output_ids: List[List[int]] = [[] for _ in prompts]

        def append_token(index: int, token: int) -> None:
            nonlocal on_first_token
            tokens = output_ids[index]
            tokens.append(token)
            if len(tokens) == 1:
                if on_first_token is not None:
                    on_first_token()
                    on_first_token = None
                if on_request_first_token is not None:
                    on_request_first_token(index)

        if len(prompts) == 1:
            params = sampling_params[0]
            if params.max_tokens > 0:
                prompt = input_ids[0]
                prompt_cache = None
                cached_prefix = self._prefix_cache
                if cached_prefix is not None:
                    prefix, cache = cached_prefix
                    if tuple(prompt[: len(prefix)]) == prefix:
                        prompt = prompt[len(prefix) - 1 :]
                        prompt_cache = deepcopy(cache)
                for token, _ in generate_step(
                    mx.array(prompt, dtype=mx.int32),
                    self.model,
                    max_tokens=params.max_tokens,
                    sampler=make_sampler(temp=0),
                    prompt_cache=prompt_cache,
                    prefill_step_size=self._prefill_step_size,
                ):
                    if not params.ignore_eos and token in self.tokenizer.eos_token_ids:
                        break
                    append_token(0, token)
        else:
            self._generate_batch(input_ids, sampling_params, append_token)

        return [{"text": self.tokenizer.decode(ids), "token_ids": ids} for ids in output_ids]

    def _generate_batch(
        self,
        input_ids: List[List[int]],
        sampling_params: List[SamplingParams],
        append_token: Callable[[int, int], None],
    ) -> None:
        indices = [index for index, params in enumerate(sampling_params) if params.max_tokens > 0]
        if not indices:
            return

        # BatchGenerator has one stop-token set for the whole batch. Handle EOS per request.
        gen = BatchGenerator(
            self.model,
            stop_tokens=set(),
            sampler=make_sampler(temp=0),
            prefill_step_size=self._prefill_step_size,
        )
        try:
            uids = gen.insert(
                [input_ids[index] for index in indices],
                max_tokens=[sampling_params[index].max_tokens for index in indices],
            )
            prompt_index_by_uid = dict(zip(uids, indices, strict=True))
            eos_token_ids = self.tokenizer.eos_token_ids
            while responses := gen.next():
                stopped_uids = []
                for response in responses:
                    index = prompt_index_by_uid[response.uid]
                    if not sampling_params[index].ignore_eos and response.token in eos_token_ids:
                        if response.finish_reason is None:
                            stopped_uids.append(response.uid)
                    else:
                        append_token(index, response.token)
                if stopped_uids:
                    gen.remove(stopped_uids)
        finally:
            gen.close()
