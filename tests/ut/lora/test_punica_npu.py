# SPDX-License-Identifier: Apache-2.0
"""Unit tests for PunicaWrapperNPU against the fused LoRA op semantics.

The python-level sgmv/bgmv prefill/decode dispatch lives inside the opaque
add_lora_shrink/add_lora_expand/add_lora ops (branched in C++ on the CPU
flag tensors), so these tests assert the flag plumbing and the python-side
branch structure instead of sgmv-vs-bgmv call selection.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.utils import AscendDeviceType


def _make_wrapper(
    *,
    is_prefill=False,
    no_lora=False,
    device_type=AscendDeviceType.A2,
    capturing=False,
    use_add_lora_kernel=False,
    use_moe_gmm=True,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper.ascend_device_type = device_type
    wrapper._in_graph_mode = Mock(return_value=capturing)
    wrapper.bgmv_shrink = Mock()
    wrapper.bgmv_expand = Mock()
    wrapper.bgmv_expand_slice = Mock()
    wrapper.sgmv_shrink = Mock()
    wrapper.sgmv_expand = Mock()
    wrapper.sgmv_expand_slice = Mock()
    # CPU flag tensors consumed by the opaque LoRA ops (see update_metadata).
    # use_moe_gmm=True keeps add_lora_fused_moe on the python per-slice bgmv
    # path; False sends eligible batches into the fused add_lora op.
    wrapper._use_gmm_shrink_cpu = torch.tensor(is_prefill, dtype=torch.bool)
    wrapper._use_gmm_expand_cpu = torch.tensor(is_prefill, dtype=torch.bool)
    wrapper._no_lora_cpu = torch.tensor(no_lora, dtype=torch.bool)
    wrapper._use_moe_gmm_cpu = torch.tensor(use_moe_gmm, dtype=torch.bool)
    wrapper._use_add_lora_cpu = torch.tensor(use_add_lora_kernel, dtype=torch.bool)
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = None
    wrapper._wrapper_id = 0
    wrapper._prefill_meta_ready = bool(is_prefill)
    # prefill_metadata is a read-only property computed from the fields above.
    # PunicaWrapperBase exposes these as read-only properties.
    wrapper.batch_size = 1
    wrapper.max_length = 1
    wrapper.token_nums = 1
    wrapper._seq_start_locs = torch.tensor([0])
    wrapper._seq_lengths = torch.tensor([1])
    wrapper._lora_indices_per_batch = torch.tensor([0])
    wrapper._token_lora_indices = torch.tensor([0, 1, 2, 3])
    wrapper._sampler_indices = torch.tensor([1, 0, 1, 0])
    wrapper.indices_len = [2, 2, 2, 2]
    return wrapper


@pytest.mark.parametrize(
    ("device_type", "max_lora_rank", "expect_torch_ops"),
    [
        (AscendDeviceType._310P, 8, True),
        (AscendDeviceType.A2, 128, True),
        (AscendDeviceType.A2, 16, False),
    ],
)
def test_punica_init_selects_kernel_backend(device_type, max_lora_rank, expect_torch_ops) -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(device_type),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=device_type,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes") as refresh,
        patch(
            "vllm.config.get_current_vllm_config",
            return_value=SimpleNamespace(
                speculative_config=None, compilation_config=SimpleNamespace(max_cudagraph_capture_size=None)
            ),
        ),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=max_lora_rank,
                max_loras=2,
                fully_sharded_loras=False,
            ),
        )
    refresh.assert_called_once()
    assert wrapper._use_native_moe_ops is (not expect_torch_ops)
    if expect_torch_ops:
        from vllm.lora.ops.torch_ops import bgmv_shrink

        assert wrapper.bgmv_shrink is bgmv_shrink
    else:
        assert wrapper.bgmv_shrink is lora_ops.bgmv_shrink


def test_add_shrink_calls_opaque_op_once() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    x = torch.ones(2, 8)
    y = (torch.zeros(2, 4), torch.zeros(2, 4))
    a = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
    with patch("torch.ops._C_ascend.add_lora_shrink", create=True) as op:
        wrapper.add_shrink(y, x, a, 0.25)
    assert op.call_count == 1
    # add_lora_shrink(y, x, lora_a, lora_indices, seq_len, token_lora_indices, scale, ...)
    assert len(op.call_args.args[0]) == 2
    assert op.call_args.args[6] == 0.25


def test_add_expand_calls_opaque_op_once() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 12)
    x = (torch.ones(2, 4), torch.ones(2, 4))
    b = (torch.ones(1, 4, 4), torch.ones(1, 8, 4))
    with patch("torch.ops._C_ascend.add_lora_expand", create=True) as op:
        wrapper.add_expand(y, x, b, (4, 8), offset_start=0, add_inputs=True)
    assert op.call_count == 1
    assert op.call_args.args[6] == [4, 8]
    assert op.call_args.args[7] == 0


def test_add_lora_embedding_skips_when_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8, dtype=torch.float16), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_not_called()


def test_add_lora_embedding_casts_input_to_fp32() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8, dtype=torch.float16)
    weights = torch.ones(2, 8, 8)
    wrapper.add_lora_embedding(y, x, weights)
    passed_x = wrapper.bgmv_expand.call_args.args[0]
    assert passed_x.dtype == torch.float32


def test_add_lora_embedding_prefill_uses_sgmv_expand() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_called_once()
    wrapper.bgmv_expand.assert_not_called()


def test_add_lora_linear_routes_to_fused_add_lora() -> None:
    wrapper = _make_wrapper(is_prefill=False, use_add_lora_kernel=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8)
    a = (torch.ones(1, 4, 8),)
    b = (torch.ones(1, 8, 4),)
    with patch("torch.ops._C_ascend.add_lora", create=True) as op:
        wrapper.add_lora_linear(y, x, a, b, 0.5, (8,))
    op.assert_called_once()


def test_add_lora_linear_single_slot_routes_to_registry() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    wrapper._single_lora_slot = True
    wrapper._wrapper_id = 7
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8)
    a = (torch.ones(1, 4, 8),)
    b = (torch.ones(1, 8, 4),)
    with (
        patch("vllm_ascend.lora.punica_npu.lora_linear") as registry,
        patch("torch.ops._C_ascend.add_lora", create=True) as fused,
    ):
        wrapper.add_lora_linear(y, x, a, b, 0.5, (8,))
    registry.assert_called_once()
    assert registry.call_args.args[0] == 7
    fused.assert_not_called()


def test_lora_linear_kernel_allocates_fp32_buffer_when_missing() -> None:
    wrapper = _make_wrapper()
    wrapper._lora_shrink_buffers = {}
    wrapper._max_num_batched_tokens = 8
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.ones(3, 8)
    y = torch.zeros(3, 16)
    a = (torch.ones(2, 4, 8),)
    b = (torch.ones(2, 16, 4),)
    wrapper._lora_linear_kernel(y, x, a, b, 1.0, (16,))
    buffer = wrapper.add_shrink.call_args.args[0]
    assert len(buffer) == 1
    assert buffer[0].shape == (3, 4)
    assert buffer[0].dtype == torch.float32
    wrapper.add_expand.assert_called_once()


def test_add_lora_linear_buffer_path_uses_shrink_expand() -> None:
    wrapper = _make_wrapper(is_prefill=False, use_add_lora_kernel=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8)
    a = (torch.ones(1, 4, 8),)
    b = (torch.ones(1, 8, 4),)
    buffer = (torch.zeros(2, 4),)
    with (
        patch("torch.ops._C_ascend.add_lora_shrink", create=True) as shrink,
        patch("torch.ops._C_ascend.add_lora_expand", create=True) as expand,
    ):
        wrapper.add_lora_linear(y, x, a, b, 0.5, (8,), buffer=buffer)
    shrink.assert_called_once()
    expand.assert_called_once()


def test_add_lora_fused_moe_builds_graph_safe_combined_index() -> None:
    wrapper = _make_wrapper(use_add_lora_kernel=False)
    max_loras, num_experts, rank, in_f, out_f = 2, 4, 8, 16, 32
    a = torch.ones(max_loras, num_experts, rank, in_f)
    b = torch.ones(max_loras, num_experts, out_f, rank)
    x = torch.ones(3, in_f)
    y = torch.zeros(3, out_f)
    mapping = torch.tensor([0, -1, 1])
    expert_ids = torch.tensor([1, 2, 3])
    adapter_enabled = torch.tensor([1, 1])
    wrapper.add_lora_fused_moe(
        y,
        x,
        (a,),
        (b,),
        expert_ids=expert_ids,
        adapter_enabled=adapter_enabled,
        token_lora_mapping=mapping,
        offset=5,
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([1, -1, 7]))
    assert wrapper.bgmv_expand_slice.call_args.args[4:6] == (5, 32)
    assert wrapper.bgmv_expand_slice.call_args.kwargs["add_inputs"] is True


def test_add_lora_fused_moe_masks_disabled_adapter_rows() -> None:
    wrapper = _make_wrapper(use_add_lora_kernel=False)
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 8),
        torch.ones(2, 8),
        (a,),
        (b,),
        expert_ids=torch.tensor([1, 2]),
        adapter_enabled=torch.tensor([0, 1]),
        token_lora_mapping=torch.tensor([0, 1]),
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([-1, 6]))


def test_add_lora_fused_moe_rejects_unexpanded_rows() -> None:
    wrapper = _make_wrapper()
    with pytest.raises(AssertionError, match="top_k_num=1"):
        wrapper.add_lora_fused_moe(
            torch.zeros(1, 4),
            torch.ones(1, 4),
            (torch.ones(1, 1, 2, 4),),
            (torch.ones(1, 1, 4, 2),),
            expert_ids=torch.tensor([0]),
            adapter_enabled=torch.tensor([1]),
            token_lora_mapping=torch.tensor([0]),
            top_k_num=2,
        )


def test_add_lora_fused_moe_scales_shrink_buffer_by_routed_weight() -> None:
    wrapper = _make_wrapper()
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    topk = torch.tensor([2.0, 4.0])
    # bgmv_shrink writes the rank-space delta into its y argument
    wrapper.bgmv_shrink.side_effect = lambda x, w, y, idx, scale: y.fill_(1.0)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 8),
        torch.ones(2, 8),
        (a,),
        (b,),
        topk_weights=topk,
        expert_ids=torch.tensor([1, 2]),
        adapter_enabled=torch.tensor([1, 1]),
        token_lora_mapping=torch.tensor([0, 1]),
        mul_routed_weight=True,
    )
    passed_delta = wrapper.bgmv_expand_slice.call_args.args[0]
    assert torch.equal(passed_delta, torch.ones(2, 2) * topk.unsqueeze(1))


def test_add_lora_fused_moe_decode_routes_to_fused_add_lora_op() -> None:
    wrapper = _make_wrapper(use_moe_gmm=False)
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    with patch("torch.ops._C_ascend.add_lora", create=True) as op:
        wrapper.add_lora_fused_moe(
            torch.zeros(2, 8),
            torch.ones(2, 8),
            (a,),
            (b,),
            expert_ids=torch.tensor([1, 2]),
            adapter_enabled=torch.tensor([1, 1]),
            token_lora_mapping=torch.tensor([0, 1]),
        )
    op.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()


def test_add_lora_logits_uses_sampler_indices() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 16)
    a = torch.ones(2, 4, 16)
    b = torch.ones(2, 8, 4)
    wrapper.add_lora_logits(y, x, a, b, scale=1.0)
    passed_indices = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(passed_indices, torch.tensor([1, 0]))


@pytest.mark.parametrize("prebuilt", [False, True])
def test_add_lora_fused_moe_shared_lora_w13_and_w2_math_matches_dense_reference(prebuilt) -> None:
    from vllm.lora.ops.torch_ops import bgmv_expand_slice, bgmv_shrink

    from vllm_ascend.lora.punica_npu import build_combined_lora_idx

    wrapper = _make_wrapper(is_prefill=False, no_lora=False)
    wrapper._use_native_moe_ops = False
    wrapper.bgmv_shrink, wrapper.bgmv_expand_slice = bgmv_shrink, bgmv_expand_slice
    torch.manual_seed(0)
    max_loras, num_experts, rank, hidden, inter, num_tokens, offset = 2, 4, 3, 6, 4, 6, 2
    slots = torch.tensor([0, 1, -1, 1, 0, 1], dtype=torch.long)
    exp_ids = torch.tensor([2, 0, 1, 3, 4, 1], dtype=torch.long)
    enabled = torch.tensor([0, 1], dtype=torch.int32)

    combined = build_combined_lora_idx(slots, exp_ids, enabled, num_experts) if prebuilt else None
    a_g, a_u = [torch.randn(max_loras, 1, rank, hidden) for _ in range(2)]
    b_g, b_u = [torch.randn(max_loras, num_experts, inter, rank) for _ in range(2)]
    x_w13 = torch.randn(num_tokens, hidden)
    y_w13_base = torch.randn(num_tokens, offset + 2 * inter)
    y_w13 = y_w13_base.clone()
    wrapper.add_lora_fused_moe(
        y_w13,
        x_w13,
        (a_g, a_u),
        (b_g, b_u),
        combined_idx=combined,
        expert_ids=None if prebuilt else exp_ids,
        adapter_enabled=enabled,
        token_lora_mapping=None if prebuilt else slots,
        offset=offset,
    )

    a_d = torch.randn(max_loras, num_experts, rank, inter)
    b_d = torch.randn(max_loras, 1, hidden, rank)
    x_w2 = torch.randn(num_tokens, inter)
    weights = torch.tensor([0.25, 0.5, 0.75, 1.25, 0.4, 0.9])
    y_w2_base = torch.randn(num_tokens, hidden)
    y_w2 = y_w2_base.clone()
    wrapper.add_lora_fused_moe(
        y_w2,
        x_w2,
        (a_d,),
        (b_d,),
        combined_idx=combined,
        expert_ids=None if prebuilt else exp_ids,
        adapter_enabled=enabled,
        token_lora_mapping=None if prebuilt else slots,
        mul_routed_weight=True,
        topk_weights=weights,
    )

    y_w13_ref, y_w2_ref = y_w13_base.clone(), y_w2_base.clone()
    for row in range(num_tokens):
        lid, eid = int(slots[row]), int(exp_ids[row])
        if lid >= 0 and eid < num_experts and enabled[lid]:
            y_w13_ref[row, offset : offset + inter] += (x_w13[row] @ a_g[lid, 0].T) @ b_g[lid, eid].T
            y_w13_ref[row, offset + inter : offset + 2 * inter] += (x_w13[row] @ a_u[lid, 0].T) @ b_u[lid, eid].T
            y_w2_ref[row] += ((x_w2[row] @ a_d[lid, eid].T) * weights[row]) @ b_d[lid, 0].T
    torch.testing.assert_close(y_w13, y_w13_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_w2, y_w2_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
def test_add_lora_fused_moe_aligns_cross_dtype_inputs_and_outputs(
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> None:
    from vllm.lora.ops import torch_ops

    wrapper = _make_wrapper(is_prefill=False, no_lora=False, device_type=AscendDeviceType.A3)
    wrapper._use_native_moe_ops = False
    seen_shrink: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []
    seen_expand: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []

    def strict_shrink(x, w, y, indices, scale):
        seen_shrink.append((x.dtype, w.dtype, y.dtype))
        assert x.dtype == w.dtype and y.dtype == torch.float32
        return torch_ops.bgmv_shrink(x, w, y, indices, scale)

    def strict_expand_slice(x, w, y, indices, y_offset, y_slice_size, add_inputs=True):
        seen_expand.append((x.dtype, w.dtype, y.dtype))
        assert x.dtype == torch.float32 and y.dtype == w.dtype
        return torch_ops.bgmv_expand_slice(x, w, y, indices, y_offset, y_slice_size, add_inputs=add_inputs)

    wrapper.bgmv_shrink, wrapper.bgmv_expand_slice = strict_shrink, strict_expand_slice
    torch.manual_seed(7)
    a_down = torch.randn(2, 2, 4, 4, dtype=weight_dtype)
    b_down = torch.randn(2, 2, 6, 4, dtype=weight_dtype)
    x = torch.randn(4, 4, dtype=act_dtype)
    y_base = torch.randn(4, 6, dtype=act_dtype)
    y = y_base.clone()
    expert_ids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    mapping = torch.tensor([0, 1, -1, 0], dtype=torch.long)

    wrapper.add_lora_fused_moe(
        y,
        x,
        (a_down,),
        (b_down,),
        expert_ids=expert_ids,
        adapter_enabled=torch.tensor([1, 1], dtype=torch.int32),
        token_lora_mapping=mapping,
    )
    assert y.dtype == act_dtype
    assert seen_shrink == [(weight_dtype, weight_dtype, torch.float32)]
    assert seen_expand == [(torch.float32, weight_dtype, weight_dtype)]
    y_ref = y_base.float()
    for row in range(4):
        slot, exp = int(mapping[row]), int(expert_ids[row])
        if slot >= 0:
            y_ref[row] += (x[row].to(weight_dtype).float() @ a_down[slot, exp].float().T) @ b_down[slot, exp].float().T
    torch.testing.assert_close(y.float(), y_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("add_inputs", [False, True])
@pytest.mark.parametrize("base_dtype", [torch.float16, torch.float32])
def test_dense_mixed_dtype_preserves_base_and_slice(add_inputs, base_dtype):
    wrapper = _make_wrapper()
    x = torch.ones(2, 4, dtype=base_dtype)
    a = (torch.ones(1, 1, 2, 4, dtype=torch.bfloat16),)
    b = (torch.ones(1, 1, 3, 2, dtype=torch.bfloat16),)
    y = torch.full((2, 6), 1.012, dtype=base_dtype)
    expected = y.clone()
    if add_inputs:
        expected[:, 2:5] += 8.0
    else:
        expected[:, 2:5] = 8.0

    def check_apply(out, inp, wa, wb, _groups, _lengths, _idx, slices, off, scale, add, *_flags):
        assert inp.dtype == wa[0].dtype and out.dtype == wb[0].dtype
        assert off == 0 and add and list(out.shape) == [2, 3] and slices == [3]
        out.add_((inp @ wa[0][0, 0].T) @ wb[0][0, 0].T * scale)

    with patch("torch.ops._C_ascend.add_lora", side_effect=check_apply, create=True):
        wrapper.add_lora(y, x, a, b, 1.0, (3,), offset_start=2, add_inputs=add_inputs)
    torch.testing.assert_close(y, expected)


def test_moe_torch_backend_uses_safe_fallback_with_group_list():
    from vllm.lora.ops.torch_ops import bgmv_expand_slice, bgmv_shrink

    wrapper = _make_wrapper(use_moe_gmm=False)
    wrapper._use_native_moe_ops = False
    wrapper.bgmv_shrink, wrapper.bgmv_expand_slice = bgmv_shrink, bgmv_expand_slice
    y = torch.ones(2, 2)
    wrapper.add_lora_fused_moe(
        y,
        torch.ones(2, 2),
        (torch.ones(1, 2, 1, 2),),
        (torch.ones(1, 2, 2, 1),),
        expert_ids=torch.tensor([0, 1]),
        group_list=torch.tensor([1, 1]),
        token_lora_mapping=torch.tensor([-1, 0]),
        adapter_enabled=torch.ones(1, dtype=torch.int32),
    )
    torch.testing.assert_close(y, torch.tensor([[1.0, 1.0], [3.0, 3.0]]))


@pytest.mark.parametrize("base_dtype,weight_dtype", [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)])
def test_embedding_and_logits_mixed_dtype_preserve_base(base_dtype, weight_dtype):
    wrapper = _make_wrapper()
    x = torch.full((2, 4), 0.25, dtype=base_dtype)
    a = torch.ones(2, 1, 2, 4, dtype=weight_dtype)
    b = torch.ones(2, 1, 4, 2, dtype=weight_dtype)
    y = torch.full((2, 4), 1.03125, dtype=base_dtype)
    expected = y + 2

    def expand(inp, weight, out, idx, add_inputs):
        assert inp.dtype == torch.float32 and out.dtype == weight.dtype
        out.add_(torch.bmm(weight[idx, 0], inp.to(weight.dtype).unsqueeze(-1)).squeeze(-1))

    def shrink(inp, weight, out, idx, scale):
        assert inp.dtype == weight.dtype and out.dtype == torch.float32
        out.copy_(torch.bmm(weight[idx, 0], inp.unsqueeze(-1)).squeeze(-1).float() * scale)

    wrapper.bgmv_expand, wrapper.bgmv_shrink = expand, shrink
    wrapper.add_lora_logits(y, x, a, b, 1.0)
    torch.testing.assert_close(y, expected)
    wrapper.add_lora_embedding(y, torch.ones(2, 2, dtype=base_dtype), b, add_inputs=False)
    torch.testing.assert_close(y, torch.full_like(y, 2))
