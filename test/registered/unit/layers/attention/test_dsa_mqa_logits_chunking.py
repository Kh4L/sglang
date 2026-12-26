"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import types
from unittest import mock

import pytest
import torch

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _budget(*, deterministic, free_bytes):
    """`mqa_logits_budget_bytes` on a stubbed 192 GiB device at
    mem_fraction_static 0.9, with `free_bytes` reported free; also whether
    free memory was queried."""
    total = 192 * 2**30
    props = types.SimpleNamespace(total_memory=total)
    mem_get_info = mock.Mock(return_value=(free_bytes, total))
    device_module = types.SimpleNamespace(
        get_device_properties=lambda index: props, mem_get_info=mem_get_info
    )
    schedule = types.SimpleNamespace(mem_fraction_static=0.9)
    exec_config = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic
        )
    )
    with (
        mock.patch.object(mqa_logits_utils, "get_device_module", lambda: device_module),
        mock.patch.object(mqa_logits_utils, "get_schedule", lambda: schedule),
        mock.patch.object(mqa_logits_utils, "get_exec", lambda: exec_config),
        mock.patch.object(mqa_logits_utils, "is_xpu", lambda: False),
        mock.patch.object(mqa_logits_utils, "is_hip", lambda: False),
    ):
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=0, allow_sync=True
        )
    return budget, mem_get_info.called


def test_free_memory_caps_the_budget():
    roomy, _ = _budget(deterministic=False, free_bytes=64 * 2**30)
    tight, queried = _budget(deterministic=False, free_bytes=2**20)
    assert queried
    assert tight < roomy


def test_deterministic_inference_budget_ignores_free_memory():
    """Free memory changes from run to run; a budget that followed it would
    change how the indexers split the logits into row chunks, and the logits
    kernel does not give a row the same result for every chunk size."""
    results = {
        _budget(deterministic=True, free_bytes=free)
        for free in (2**20, 2**30, 64 * 2**30)
    }
    assert len(results) == 1
    ((budget, queried),) = results
    assert not queried
    assert budget == _budget(deterministic=False, free_bytes=64 * 2**30)[0]


def test_torch_packed_mqa_scores_respect_request_boundaries(monkeypatch):
    """Packed prefill must honor the Torch fallback and mask adjacent keys in each chunk."""
    from sglang.kernels.ops.attention.dsv4 import topk
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention import sparse_mqa_backend as mqa
    from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn

    lens = torch.tensor([2049, 2], dtype=torch.int32)
    keys = torch.zeros(2051, 128)
    keys[[0, 2048, 2049, 2050], 0] = torch.tensor([1.0, 2.0, -4.0, float("nan")])
    scales = torch.ones(2051, 1)
    scales[2048:2050, 0] = torch.tensor([2.0, 4.0])
    packed = keys.to(torch.float8_e4m3fn).view(torch.uint8), scales.view(torch.uint8)
    backend = types.SimpleNamespace(
        index_topk=2048,
        ordered=False,
        req_to_token=torch.arange(2 * 2049).view(2, 2049),
        token_to_kv_pool=types.SimpleNamespace(
            get_index_k_scale_buffer=lambda *_: packed
        ),
    )
    batch = types.SimpleNamespace(
        req_pool_indices=torch.arange(2), seq_lens=lens, seq_lens_cpu=lens
    )
    rows = mqa.SparseMqaRows(torch.arange(2), torch.tensor([2049, 1]))
    q = torch.zeros(2, 2, 128)
    q[:, 0, 0], q[:, 1, 0] = 1, -1
    chunks = []
    monkeypatch.setattr(mqa, "_score_chunk_size", lambda _: 1)
    monkeypatch.setattr(
        topk, "topk_transform_packed_v2", lambda scores, *_, **kw: chunks.append(scores)
    )
    resolve_fp8_mqa_logits_fn.cache_clear()
    try:
        with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
            mqa.SparseMqaAttnBackend._topk_slots(
                backend,
                types.SimpleNamespace(layer_id=0),
                batch,
                rows,
                max_len=2049,
                index_q=q.to(torch.float8_e4m3fn),
                index_weights=torch.tensor([[2.0, 3.0], [2.0, 3.0]]),
            )
    finally:
        resolve_fp8_mqa_logits_fn.cache_clear()
    expected = torch.zeros(2, 2052)
    expected[0, 0], expected[0, 2048], expected[1, 2049] = 2, 8, 48
    torch.testing.assert_close(torch.cat(chunks), expected)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
