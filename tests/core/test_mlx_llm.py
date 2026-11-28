import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

pytest.importorskip("mlx_lm")

import minisgl.llm.mlx as mlx_llm
from minisgl.core import SamplingParams
from minisgl.llm.mlx import MLXLLM


@pytest.fixture
def backend(monkeypatch):
    tokenizer = SimpleNamespace(
        encode=Mock(return_value=[1, 4, 7]),
        decode=Mock(side_effect=lambda ids: " ".join(map(str, ids))),
        eos_token_ids={98, 99},
    )
    model = Mock()
    load = Mock(return_value=(model, tokenizer))
    calls = []
    request_caches = []
    tokens = [10, 11, 12]

    def generate_step(
        prompt, actual_model, *, max_tokens, sampler, prompt_cache=None, prefill_step_size=2048
    ):
        calls.append((prompt, actual_model, max_tokens, sampler))
        request_caches.append(prompt_cache)
        if prompt_cache is not None:
            prompt_cache[0].state.append("decoded")
        for token in tokens[:max_tokens]:
            yield token, None

    mx = SimpleNamespace(
        array=lambda ids, dtype: list(ids),
        int32="int32",
        stream=lambda _: nullcontext(),
        eval=Mock(),
    )
    sampler = Mock(return_value=object())
    batch_generator = Mock()
    prefix_cache = [SimpleNamespace(state=["prefilled"])]
    make_prompt_cache = Mock(return_value=prefix_cache)
    monkeypatch.setattr(mlx_llm, "mx", mx)
    monkeypatch.setattr(mlx_llm, "load", load)
    monkeypatch.setattr(mlx_llm, "BatchGenerator", batch_generator)
    monkeypatch.setattr(mlx_llm, "generate_step", generate_step)
    monkeypatch.setattr(mlx_llm, "generation_stream", object())
    monkeypatch.setattr(mlx_llm, "make_prompt_cache", make_prompt_cache)
    monkeypatch.setattr(mlx_llm, "make_sampler", sampler)
    llm = MLXLLM("local-qwen3")
    load.assert_called_once_with("local-qwen3")
    return SimpleNamespace(
        llm=llm,
        tokenizer=tokenizer,
        model=model,
        calls=calls,
        tokens=tokens,
        sampler=sampler,
        batch_generator=batch_generator,
        prefix_cache=prefix_cache,
        request_caches=request_caches,
    )


def test_raw_prompt_and_token_limit(backend):
    on_first_token = Mock(side_effect=backend.tokenizer.decode.assert_not_called)
    result = backend.llm.generate(
        ["raw prompt"], SamplingParams(max_tokens=2), on_first_token=on_first_token
    )

    assert result == [{"text": "10 11", "token_ids": [10, 11]}]
    backend.tokenizer.encode.assert_called_once_with("raw prompt")
    backend.sampler.assert_called_once_with(temp=0)
    assert backend.calls == [([1, 4, 7], backend.model, 2, backend.sampler.return_value)]
    on_first_token.assert_called_once_with()


def test_token_prompt_and_repeated_requests(backend):
    prompt = [2, 3]
    params = [SamplingParams(temperature=0.6, top_k=1, max_tokens=1)]

    first = backend.llm.generate([prompt], params)
    second = backend.llm.generate([prompt], params)

    assert first == second == [{"text": "10", "token_ids": [10]}]
    assert first[0]["token_ids"] is not second[0]["token_ids"]
    assert prompt == [2, 3]
    assert len(backend.calls) == 2
    assert backend.sampler.call_args_list == [call(temp=0), call(temp=0)]
    backend.tokenizer.encode.assert_not_called()


def test_shared_prefix_prefills_in_chunks_and_reuses_independent_caches(backend):
    llm = MLXLLM("local-qwen3", prefill_step_size=2)
    prefix = [1, 2, 3, 4]
    llm.set_prefix_cache(prefix)
    assert backend.model.call_args_list == [
        call([[1, 2]], cache=backend.prefix_cache),
        call([[3]], cache=backend.prefix_cache),
    ]

    params = SamplingParams(max_tokens=1)
    llm.generate([prefix], params)
    llm.generate([[1, 2, 3, 4, 5]], params)
    llm.generate([[1, 2, 3, 9, 5]], params)
    llm.set_prefix_cache(None)
    llm.generate([prefix], params)

    assert [args[0] for args in backend.calls] == [[4], [4, 5], [1, 2, 3, 9, 5], prefix]
    first, second, miss, cleared = backend.request_caches
    assert first is not second
    assert first[0].state == second[0].state == ["prefilled", "decoded"]
    assert backend.prefix_cache[0].state == ["prefilled"]
    assert miss is None and cleared is None


@pytest.mark.parametrize("eos", [98, 99])
@pytest.mark.parametrize("ignore_eos", [False, True])
def test_eos(backend, eos, ignore_eos):
    backend.tokens[:] = [10, eos, 11]

    [result] = backend.llm.generate([[1]], SamplingParams(max_tokens=3, ignore_eos=ignore_eos))

    assert result["token_ids"] == ([10, eos, 11] if ignore_eos else [10])


@pytest.mark.parametrize("prompts", [[[1]], [[1], [2]]])
def test_zero_max_tokens_does_not_run_model(backend, prompts):
    on_first_token = Mock()
    assert backend.llm.generate(
        prompts, SamplingParams(max_tokens=0), on_first_token=on_first_token
    ) == [{"text": "", "token_ids": []} for _ in prompts]
    assert backend.calls == []
    backend.batch_generator.assert_not_called()
    on_first_token.assert_not_called()


def test_batch_handles_request_limits_and_eos_in_input_order(backend):
    generator = backend.batch_generator.return_value
    generator.insert.return_value = [10, 20, 30]
    generator.next.side_effect = [
        [
            SimpleNamespace(uid=30, token=12, finish_reason="length"),
            SimpleNamespace(uid=20, token=98, finish_reason=None),
            SimpleNamespace(uid=10, token=98, finish_reason=None),
        ],
        [SimpleNamespace(uid=10, token=11, finish_reason="length")],
        [],
    ]
    on_first_token = Mock()
    on_request_first_token = Mock()
    results = backend.llm.generate(
        [[1], [2], [3], [4]],
        [
            SamplingParams(max_tokens=2, ignore_eos=True),
            SamplingParams(max_tokens=0),
            SamplingParams(max_tokens=3),
            SamplingParams(max_tokens=1),
        ],
        on_first_token=on_first_token,
        on_request_first_token=on_request_first_token,
    )

    assert results == [
        {"text": "98 11", "token_ids": [98, 11]},
        {"text": "", "token_ids": []},
        {"text": "", "token_ids": []},
        {"text": "12", "token_ids": [12]},
    ]
    generator.insert.assert_called_once_with([[1], [3], [4]], max_tokens=[2, 3, 1])
    generator.remove.assert_called_once_with([20])
    generator.close.assert_called_once_with()
    on_first_token.assert_called_once_with()
    assert on_request_first_token.call_args_list == [call(3), call(0)]


def test_batch_closes_generator_on_error(backend):
    generator = backend.batch_generator.return_value
    generator.insert.return_value = [0, 1]
    generator.next.side_effect = RuntimeError("batch failed")

    with pytest.raises(RuntimeError, match="batch failed"):
        backend.llm.generate([[1], [2]], SamplingParams(max_tokens=1))

    generator.close.assert_called_once_with()


@pytest.mark.parametrize(
    "prompts, params, message",
    [
        ([], SamplingParams(), "at least one prompt"),
        (["a"], [], "one SamplingParams per prompt"),
        (["a", "b"], [SamplingParams()], "one SamplingParams per prompt"),
        (["a"], [SamplingParams(), SamplingParams()], "one SamplingParams per prompt"),
        (["a"], SamplingParams(temperature=0.6), "greedy"),
        (["a"], SamplingParams(top_p=0.9), "greedy"),
        (["a"], SamplingParams(max_tokens=-1), "non-negative"),
        ([[]], SamplingParams(), "at least one token"),
        ([[1], []], SamplingParams(max_tokens=0), "at least one token"),
    ],
)
def test_unsupported_inputs(backend, prompts, params, message):
    with pytest.raises(ValueError, match=message):
        backend.llm.generate(prompts, params)
    assert backend.calls == []
    backend.batch_generator.assert_not_called()


def test_qwen3_checkpoint_greedy():
    model_path = os.environ.get("MINISGL_TEST_MLX_MODEL")
    if model_path is None:
        pytest.skip("Set MINISGL_TEST_MLX_MODEL to a local Qwen3-0.6B checkpoint")
    llm = MLXLLM(model_path)
    params = SamplingParams(max_tokens=2)
    prompt = "The capital of France is"

    first = llm.generate([prompt], params)
    second = llm.generate([llm.tokenizer.encode(prompt)], [params])

    assert first == second == [{"text": " Paris.", "token_ids": [12095, 13]}]

    prefix = llm.tokenizer.encode(prompt)[:-2]
    uncached_prefix = llm.generate([prefix], params)
    llm.set_prefix_cache(prefix)
    assert llm.generate([prompt], params) == first
    assert llm.generate([prefix], params) == uncached_prefix
    llm.set_prefix_cache(None)

    prompts = [prompt, "The capital of Japan is"]
    batched = llm.generate(prompts, params)
    assert batched == llm.generate([llm.tokenizer.encode(text) for text in prompts], params)
    assert batched == [first[0], {"text": " Tokyo.", "token_ids": [26194, 13]}]

    tokenizer = llm.tokenizer
    llm.tokenizer = SimpleNamespace(
        encode=tokenizer.encode, decode=tokenizer.decode, eos_token_ids={12095}
    )
    mixed = llm.generate(
        [prompt] * 3,
        [
            SamplingParams(max_tokens=2),
            SamplingParams(max_tokens=1, ignore_eos=True),
            SamplingParams(max_tokens=0),
        ],
    )
    assert [result["token_ids"] for result in mixed] == [[], [12095], []]
