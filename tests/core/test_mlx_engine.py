import os
from types import SimpleNamespace
from typing import cast

import pytest

pytest.importorskip("mlx_lm")

import minisgl.distributed.info as tp_info
import mlx.core as mx
import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.engine.mlx_engine import MLXEngine
from minisgl.engine.mlx_sample import MLXSampler
from minisgl.engine.sample import BatchSamplingArgs
from minisgl.env import ENV
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.llm import LLM
from minisgl.message import AbortBackendMsg
from mlx_lm.generate import generate_step
from transformers import Qwen3Config, Qwen3ForCausalLM

PROMPT = [1, 4, 7, 10, 12]


@pytest.fixture
def tiny_qwen3(tmp_path, monkeypatch):
    monkeypatch.setattr(tp_info, "_TP_INFO", None)
    monkeypatch.setattr(
        "minisgl.scheduler.scheduler.load_tokenizer",
        lambda _: SimpleNamespace(eos_token_id=-1, decode=str),
    )
    torch.manual_seed(7)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=32,
            tie_word_embeddings=True,
            initializer_range=0.5,
        )
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def make_llm(model_path: str, **kwargs) -> LLM:
    return LLM(model_path, device="mlx", num_page_override=32, cache_type="naive", **kwargs)


def mlx_engine(llm: LLM) -> MLXEngine:
    """llm.engine, narrowed from Engine | MLXEngine for the type checker."""
    assert isinstance(llm.engine, MLXEngine)
    return llm.engine


def greedy_without_cache(llm: LLM, prompt: list[int], max_tokens: int) -> list[int]:
    ids = list(prompt)
    for _ in range(max_tokens):
        logits = mlx_engine(llm).model(mx.array([ids]))
        ids.append(int(mx.argmax(logits[0, -1])))
    return ids[len(prompt) :]


# Each engine step should start the computation once (mx.async_eval), never block inside
# forward_batch (mx.eval, mx.array.item or mx.array.tolist), and be waited on once
# through its event.
ONE_LAUNCH_ONE_WAIT = [1, 0, 1]  # [launches, blocking syncs, waits]


def record_steps(llm: LLM, monkeypatch) -> list[tuple[str, str, list[int], list[int]]]:
    """Record (phase, request type, uids, [launches, blocking syncs, waits]) per step.

    Waits are counted on the event that forward_batch returns, so they fill in once the
    scheduler processes the step.
    """
    steps = []
    counts = {"launch": 0, "block": 0}

    def counting(key, fn):
        def wrapper(*args):
            counts[key] += 1
            return fn(*args)

        return wrapper

    forward = llm.engine.forward_batch

    def capture(batch, args):
        before = dict(counts)
        output = forward(batch, args)
        sync = [counts["launch"] - before["launch"], counts["block"] - before["block"], 0]
        event, synchronize = output.copy_done_event, output.copy_done_event.synchronize

        def counting_synchronize():
            sync[2] += 1
            synchronize()

        monkeypatch.setattr(event, "synchronize", counting_synchronize)
        kinds = {type(req).__name__ for req in batch.reqs}
        uids = [req.uid for req in batch.reqs]
        steps.append((batch.phase, "/".join(sorted(kinds)), uids, sync))
        return output

    monkeypatch.setattr(mx, "async_eval", counting("launch", mx.async_eval))
    monkeypatch.setattr(mx, "eval", counting("block", mx.eval))
    monkeypatch.setattr(mx.array, "item", counting("block", mx.array.item))
    monkeypatch.setattr(mx.array, "tolist", counting("block", mx.array.tolist))
    monkeypatch.setattr(llm.engine, "forward_batch", capture)
    return steps


def test_chunked_prefill_and_decode_reuse_one_cache(tiny_qwen3, monkeypatch):
    llm = make_llm(tiny_qwen3, max_extend_tokens=3)
    try:
        expected = greedy_without_cache(llm, PROMPT, 3)
        steps = record_steps(llm, monkeypatch)
        for _ in range(2):  # a repeated request must not see the previous request's KV
            steps.clear()
            [result] = llm.generate([PROMPT], SamplingParams(max_tokens=3))

            assert result["token_ids"] == expected
            assert steps == [
                ("prefill", "ChunkedReq", [0], ONE_LAUNCH_ONE_WAIT),
                ("prefill", "Req", [0], ONE_LAUNCH_ONE_WAIT),
                ("decode", "Req", [0], ONE_LAUNCH_ONE_WAIT),
                ("decode", "Req", [0], ONE_LAUNCH_ONE_WAIT),
            ]
            assert mlx_engine(llm)._request_caches == {}
            llm.cache_manager.check_integrity()
    finally:
        llm.shutdown()


def test_requests_join_and_leave_the_batch(tiny_qwen3, monkeypatch):
    llm = make_llm(tiny_qwen3)
    try:
        prompts = [[1, 4, 7], [2, 5]]
        expected = [
            greedy_without_cache(llm, prompts[0], 2),
            greedy_without_cache(llm, prompts[1], 4),
        ]
        steps = record_steps(llm, monkeypatch)
        results = llm.generate(
            prompts, [SamplingParams(max_tokens=2), SamplingParams(max_tokens=4)]
        )

        assert [result["token_ids"] for result in results] == expected
        assert [(phase, uids, sync) for phase, _, uids, sync in steps] == [
            ("prefill", [0, 1], ONE_LAUNCH_ONE_WAIT),
            ("decode", [0, 1], ONE_LAUNCH_ONE_WAIT),
            ("decode", [1], ONE_LAUNCH_ONE_WAIT),
            ("decode", [1], ONE_LAUNCH_ONE_WAIT),
        ]
        assert mlx_engine(llm)._request_caches == {}
        llm.cache_manager.check_integrity()
    finally:
        llm.shutdown()


@pytest.mark.parametrize("overlap", [True, False])
def test_eos_stops_a_request_without_extra_tokens(tiny_qwen3, monkeypatch, overlap):
    monkeypatch.setattr(ENV.DISABLE_OVERLAP_SCHEDULING, "value", not overlap)
    llm = make_llm(tiny_qwen3)
    try:
        other = [2, 5]
        full = greedy_without_cache(llm, PROMPT, 6)
        other_full = greedy_without_cache(llm, other, 6)
        # Pick an EOS that first appears mid-output and never in the other request, so the
        # stop point is unique and a later decode step is still in flight when it is seen.
        stop = next(i for i in range(1, len(full) - 1) if full[i] not in full[:i] + other_full)
        llm.eos_token_id = full[stop]

        results = llm.generate(
            [PROMPT, other],
            [SamplingParams(max_tokens=6), SamplingParams(max_tokens=6, ignore_eos=True)],
        )

        assert results[0]["token_ids"] == full[:stop]  # neither EOS nor anything after it
        assert results[1]["token_ids"] == other_full
        assert mlx_engine(llm)._request_caches == {}
        llm.cache_manager.check_integrity()
    finally:
        llm.shutdown()


def test_overlap_and_normal_loops_send_the_same_messages(tiny_qwen3, monkeypatch):
    """The overlap loop must report exactly what the normal loop does.

    The scheduler code is shared with CUDA, so comparing both loops on MLX covers EOS and
    length limits, including when a request finishes while the next step runs.
    """
    prompts = [PROMPT, [2, 5], [3, 9], [6]]
    params = [
        SamplingParams(max_tokens=6),
        SamplingParams(max_tokens=6, ignore_eos=True),
        SamplingParams(max_tokens=2),
        SamplingParams(max_tokens=1),
    ]
    sent = {}
    eos = None
    for overlap in (True, False):
        monkeypatch.setattr(ENV.DISABLE_OVERLAP_SCHEDULING, "value", not overlap)
        monkeypatch.setattr(tp_info, "_TP_INFO", None)
        llm = make_llm(tiny_qwen3, max_extend_tokens=4)
        try:
            if eos is None:  # a token that first appears mid-output of the first request
                full = greedy_without_cache(llm, PROMPT, 6)
                eos = full[next(i for i in range(1, len(full) - 1) if full[i] not in full[:i])]
            llm.eos_token_id = eos
            messages, send_result = sent.setdefault(overlap, {}), llm.send_result

            def record(reply, messages=messages, send_result=send_result):
                for msg in reply:
                    messages.setdefault(msg.uid, []).append((msg.next_token, msg.finished))
                send_result(reply)

            llm.send_result = record
            llm.generate(prompts, params)
        finally:
            llm.shutdown()

    assert sent[True] == sent[False]  # per request: the same tokens and finished flags


def test_abort_releases_the_request_cache(tiny_qwen3):
    llm = make_llm(tiny_qwen3, max_extend_tokens=3)
    try:
        llm.pending_requests = [(PROMPT, SamplingParams(max_tokens=2))]
        llm.normal_loop()  # first prefill chunk only
        assert list(mlx_engine(llm)._request_caches) == [0]

        llm._process_one_msg(AbortBackendMsg(uid=0))

        assert mlx_engine(llm)._request_caches == {}
        assert llm.table_manager.available_size == llm.table_manager._max_running_reqs
        llm.cache_manager.check_integrity()
    finally:
        llm.shutdown()


def test_engine_rejects_kv_it_does_not_hold(tiny_qwen3):
    llm = make_llm(tiny_qwen3)
    try:
        req = Req(
            input_ids=torch.tensor(PROMPT, dtype=torch.int32),
            table_idx=0,
            cached_len=2,  # as if a prefix cache had matched two tokens
            output_len=1,
            uid=5,
            sampling_params=SamplingParams(),
            cache_handle=NaiveCacheHandle(),
        )
        batch = Batch(reqs=[req], phase="prefill")
        with pytest.raises(RuntimeError, match="no KV"):
            llm.engine.forward_batch(batch, llm.engine.sampler.prepare(batch))
    finally:
        llm.shutdown()


def test_rejects_prefix_sharing(tiny_qwen3):
    with pytest.raises(ValueError, match="cache_type='naive'"):
        LLM(tiny_qwen3, device="mlx", num_page_override=32)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_rejects_cpu_and_mps(tiny_qwen3, device):
    with pytest.raises(ValueError, match="use 'cuda' or 'mlx'"):
        LLM(tiny_qwen3, device=device, num_page_override=32, cache_type="naive")


@pytest.mark.parametrize(
    "temperature, top_k, top_p, support",
    [
        (1.0, None, 1.0, {0, 1, 2, 3}),
        (1e-6, None, 1.0, {0}),
        (1.0, 2, 1.0, {0, 1}),
        (1.0, None, 0.6, {0, 1}),  # token 1 reaches the cutoff and is kept
        (1.0, None, 0.45, {0}),
        # Temperature applies before top-p. MLX-LM filters first and would keep {0, 1}.
        (2.0, None, 0.7, {0, 1, 2}),
    ],
)
def test_sample_applies_top_k_temperature_then_top_p(temperature, top_k, top_p, support):
    probs = [0.5, 0.3, 0.15, 0.05]
    draws = 400
    args = BatchSamplingArgs(
        temperatures=torch.full((draws,), temperature),
        top_k=None if top_k is None else torch.full((draws,), top_k),
        top_p=torch.full((draws,), top_p),
    )
    logits = mx.log(mx.array([probs] * draws))

    mx.random.seed(0)
    sampler = MLXSampler(vocab_size=len(probs))

    tokens = cast(list[int], sampler.sample(logits, args).tolist())  # [B] -> a list

    assert set(tokens) == support


@pytest.mark.parametrize(
    "params_and_support",
    [
        [
            (SamplingParams(), {0}),  # greedy, with temperature 0 in a mixed batch
            (SamplingParams(temperature=1.0), {0, 1, 2, 3}),
            (SamplingParams(temperature=1.0, top_k=3), {0, 1, 2}),
            (SamplingParams(temperature=1.0, top_k=2), {0, 1}),
            (SamplingParams(temperature=1.0, top_p=0.45), {0}),
        ],
        # Every row has a top-k, so the sorted rows are cut to the largest k.
        [
            (SamplingParams(temperature=1.0, top_k=3), {0, 1, 2}),
            (SamplingParams(temperature=1.0, top_k=2), {0, 1}),
            (SamplingParams(temperature=1.0, top_k=3, top_p=0.6), {0, 1}),
            (SamplingParams(temperature=1.0, top_k=1), {0}),
        ],
    ],
    ids=["mixed", "all-top-k"],
)
def test_each_row_is_sampled_with_its_own_params(params_and_support):
    """One batched call must not mix up the requests' temperatures, top-k and top-p."""
    probs = [0.5, 0.3, 0.15, 0.05]
    draws = 200
    # prepare() reads only sampling_params, so a namespace stands in for each Req.
    reqs = [SimpleNamespace(sampling_params=p) for p, _ in params_and_support] * draws
    sampler = MLXSampler(vocab_size=len(probs))
    args = sampler.prepare(Batch(reqs=cast(list[Req], reqs), phase="decode"))
    logits = mx.log(mx.array([probs] * len(reqs)))

    mx.random.seed(0)
    tokens = cast(list[int], sampler.sample(logits, args).tolist())  # [B] -> a list

    n = len(params_and_support)
    for i, (_, support) in enumerate(params_and_support):
        assert set(tokens[i::n]) == support


def test_sampling_params_in_a_mixed_batch(tiny_qwen3, monkeypatch):
    llm = make_llm(tiny_qwen3)
    try:
        greedy = greedy_without_cache(llm, PROMPT, 3)
        params = [
            SamplingParams(max_tokens=3),
            SamplingParams(temperature=0.8, top_k=5, top_p=0.9, max_tokens=3),
        ]
        steps = record_steps(llm, monkeypatch)
        runs = []
        for seed in [0, 0, 1, 2, 3]:
            mx.random.seed(seed)
            results = llm.generate([PROMPT] * 2, params)
            runs.append([cast(list[int], result["token_ids"]) for result in results])

        assert runs[0] == runs[1]  # the MLX seed controls sampling
        assert len({tuple(sampled) for _, sampled in runs}) > 1  # the request is sampled
        assert all(greedy_ids == greedy for greedy_ids, _ in runs)  # greedy ones are unaffected
        assert all(0 <= token < 32 for _, sampled in runs for token in sampled)
        assert all(sync == ONE_LAUNCH_ONE_WAIT for *_, sync in steps)
        assert mlx_engine(llm)._request_caches == {}
    finally:
        llm.shutdown()


def test_qwen3_checkpoint_matches_mlx_lm(monkeypatch):
    model_path = os.environ.get("MINISGL_TEST_MLX_MODEL")
    if model_path is None:
        pytest.skip("Set MINISGL_TEST_MLX_MODEL to a local Qwen3-0.6B checkpoint")
    monkeypatch.setattr(tp_info, "_TP_INFO", None)
    prompts = ["Hi", "The capital of France is"]
    params = [
        SamplingParams(max_tokens=2, ignore_eos=True),
        SamplingParams(max_tokens=4, ignore_eos=True),
    ]

    llm = make_llm(model_path)
    try:
        steps = record_steps(llm, monkeypatch)
        budget, llm.prefill_budget = llm.prefill_budget, 3  # split the prompt into two chunks
        assert llm.generate([prompts[1]], SamplingParams(max_tokens=2)) == [
            {"text": " Paris.", "token_ids": [12095, 13]}
        ]
        assert [step[:2] for step in steps] == [
            ("prefill", "ChunkedReq"),
            ("prefill", "Req"),
            ("decode", "Req"),
        ]
        # Prefill whole prompts, as MLX-LM does, so BF16 chunk boundaries cannot differ.
        llm.prefill_budget = budget
        batched = [result["token_ids"] for result in llm.generate(prompts, params)]
        assert mlx_engine(llm)._request_caches == {}

        # MLX-LM's own greedy generation loop, one prompt at a time, is the reference.
        expected = [
            [
                token
                for token, _ in generate_step(
                    mx.array(llm.tokenizer.encode(prompt)),
                    mlx_engine(llm).model,
                    max_tokens=p.max_tokens,
                )
            ]
            for prompt, p in zip(prompts, params)
        ]
        assert batched == expected
    finally:
        llm.shutdown()
