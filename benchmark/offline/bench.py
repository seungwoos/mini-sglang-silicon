# Adapted from: https://github.com/GeeeekExplorer/nano-vllm/blob/main/bench.py

import argparse
import time
from random import Random
from typing import Callable

import torch
from minisgl.core import SamplingParams
from minisgl.llm import LLM
from minisgl.message import DetokenizeMsg


class TimedLLM(LLM):
    on_first_token: Callable[[], None] | None = None

    def offline_send_result(self, reply: list[DetokenizeMsg]) -> None:
        super().offline_send_result(reply)
        if self.on_first_token is not None and any(
            self.status_map[msg.uid].output_ids for msg in reply
        ):
            self.on_first_token()
            self.on_first_token = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark offline token generation.")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Model ID or local path.")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu", "mlx"], default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--num-pages", type=int, help="KV cache page count (required on CPU, MPS and MLX)."
    )
    parser.add_argument(
        "--num-seqs", type=int, help="Request count (default: 1 for MLX, 256 otherwise)."
    )
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature (default: 0 for MLX, 0.6 otherwise).",
    )
    args = parser.parse_args()

    is_cuda = args.device == "cuda"
    is_mlx = args.device == "mlx"
    num_seqs = args.num_seqs if args.num_seqs is not None else (1 if is_mlx else 256)
    temperature = args.temperature if args.temperature is not None else (0.0 if is_mlx else 0.6)
    if min(num_seqs, args.max_input_len, args.max_output_len) <= 0:
        parser.error("Sequence count and token lengths must be positive.")
    if not is_cuda and (args.num_pages is None or args.num_pages <= 1):
        parser.error("CPU, MPS and MLX require --num-pages greater than 1.")
    if is_mlx and args.dtype is not None:
        parser.error("MLX uses the checkpoint dtype.")

    page_size = 256 if is_cuda else 1
    max_seq_len = 4096
    if args.num_pages is not None:
        max_seq_len = min(max_seq_len, args.num_pages * page_size)
    if args.max_input_len + args.max_output_len > max_seq_len:
        parser.error(f"The maximum input and output lengths must fit in {max_seq_len} tokens.")

    if is_mlx:
        from mlx.core import get_peak_memory, reset_peak_memory

    dtype = "checkpoint" if is_mlx else args.dtype or ("bfloat16" if is_cuda else "float32")
    llm = TimedLLM(
        args.model,
        device=args.device,
        dtype=torch.bfloat16 if is_mlx else getattr(torch, dtype),  # MLX ignores it
        max_seq_len_override=4096,
        max_extend_tokens=16384,
        cuda_graph_max_bs=256,
        page_size=page_size,
        cache_type="radix" if is_cuda else "naive",
        num_page_override=args.num_pages,
    )

    try:
        rng = Random(0)
        max_token_id = min(10000, llm.tokenizer.vocab_size - 1)
        min_input_len = min(100, args.max_input_len)
        min_output_len = min(100, args.max_output_len)
        prompt_token_ids = [
            [
                rng.randint(0, max_token_id)
                for _ in range(rng.randint(min_input_len, args.max_input_len))
            ]
            for _ in range(num_seqs)
        ]
        sampling_params = [
            SamplingParams(
                temperature=temperature,
                ignore_eos=True,
                max_tokens=rng.randint(min_output_len, args.max_output_len),
            )
            for _ in range(num_seqs)
        ]
        warmup_count = num_seqs if is_mlx else 1
        llm.generate(
            prompt_token_ids[:warmup_count],
            [
                SamplingParams(
                    temperature=temperature, ignore_eos=True, max_tokens=min(2, params.max_tokens)
                )
                for params in sampling_params[:warmup_count]
            ],
        )
        if is_mlx:
            reset_peak_memory()

        first_token_at: list[float] = []
        if num_seqs == 1:
            llm.on_first_token = lambda: first_token_at.append(time.perf_counter())

        started_at = time.perf_counter()
        results = llm.generate(prompt_token_ids, sampling_params)
        elapsed = time.perf_counter() - started_at
        total_tokens = sum(len(result["token_ids"]) for result in results)
        throughput = total_tokens / elapsed
        print(f"Device: {args.device}, dtype: {dtype}, Requests: {len(results)}")
        print(f"Total: {total_tokens}tok, Time: {elapsed:.2f}s, Throughput: {throughput:.2f}tok/s")
        if first_token_at:
            print(f"TTFT: {(first_token_at[0] - started_at) * 1000:.2f} ms")
        if is_mlx:
            print(f"MLX peak device memory: {get_peak_memory() / 1024**2:.2f} MiB")
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
