from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx
import torch

from .sample import BatchSamplingArgs

if TYPE_CHECKING:
    from minisgl.core import Batch


def sample_impl(logits: mx.array, args: BatchSamplingArgs) -> mx.array:
    assert args.temperatures is not None
    temperatures = mx.array(args.temperatures.numpy())
    greedy = temperatures == 0.0
    temperatures = mx.where(greedy, 1.0, temperatures)[:, None]  # no division by zero
    if args.top_k is None and args.top_p is None:
        sampled = mx.random.categorical(logits / temperatures, axis=-1)
    else:
        # No row keeps more tokens than the largest top-k, so drop the rest after sorting.
        width = int(args.top_k.max()) if args.top_k is not None else logits.shape[-1]
        order = mx.argsort(-logits, axis=-1)[:, :width]  # per row, best token first
        sorted_logits = mx.take_along_axis(logits, order, axis=-1)
        if args.top_k is not None:
            rank = mx.arange(order.shape[-1])
            top_k = mx.array(args.top_k.numpy())[:, None]
            sorted_logits = mx.where(rank < top_k, sorted_logits, -mx.inf)
        probs = mx.softmax(sorted_logits / temperatures, axis=-1)
        if args.top_p is not None:
            # Keep the first token that reaches the cutoff as well. Rows with top_p 1 skip
            # the filter, so float32 rounding cannot drop their tail.
            top_p = mx.array(args.top_p.numpy())[:, None]
            cut = (mx.cumsum(probs, axis=-1) - probs >= top_p) & (top_p < 1.0)
            probs = mx.where(cut, 0.0, probs)
        index = mx.random.categorical(mx.log(probs), axis=-1)
        sampled = mx.take_along_axis(order, index[:, None], axis=-1)[:, 0]
    return mx.where(greedy, mx.argmax(logits, axis=-1), sampled)


@dataclass
class MLXSampler:
    vocab_size: int

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6
        ts = [0.0 if p.is_greedy else max(p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        temperatures = torch.tensor(ts, dtype=torch.float32)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = torch.tensor(top_ks, dtype=torch.int32)
        if any(p < 1.0 for p in top_ps):
            top_p = torch.tensor(top_ps, dtype=torch.float32)
        return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p)

    def sample(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array:  # [B, V] -> [B]
        if args.temperatures is None:  # greedy sampling
            return mx.argmax(logits, axis=-1)

        return sample_impl(logits.astype(mx.float32), args)
