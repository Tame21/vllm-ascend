from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu  # noqa: F401 -- registers torch.npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.lora.quant_moe import (
    _apply_moe_activation,
    _fused_w13_epilogue_eligible,
    _lora_overlap_eligible,
    quant_apply_mlp_with_moe_lora,
    validate_quant_moe_lora_activation_input,
)
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.quantization.quant_type import QuantType

QUANT_MOE = "vllm_ascend.lora.quant_moe"
MOE_MLP = "vllm_ascend.ops.fused_moe.moe_mlp"


def _make_input(**overrides) -> MoEMlpComputeInput:
    values = dict(
        hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
        group_list=torch.tensor([1, 1], dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=MoEWeights(
            w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
            w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
            w1_scale=[torch.ones(1, 6)],
            w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
        ),
        quant=MoEQuantParams(quant_type=QuantType.W8A8),
        fusion=True,
        activation="silu",
        expanded_row_idx=torch.tensor([0, 1], dtype=torch.int32),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        lora_context=SimpleNamespace(
            use_ep=False,
            top_k=2,
            punica_wrapper=SimpleNamespace(token_lora_indices=torch.zeros(64, dtype=torch.long)),
            adapter_enabled=torch.ones(3, dtype=torch.int32),
            w13_lora_a_stacked=(torch.empty(2, 8, 4, 32),),
            w13_lora_b_stacked=(torch.empty(2, 8, 32, 4),),
        ),
    )
    values.update(overrides)
    return MoEMlpComputeInput(**values)


@pytest.mark.parametrize(
    ("comm_type", "mlp_input"),
    [
        (MoECommType.ALLGATHER, _make_input()),
        (
            MoECommType.ALLTOALL,
            _make_input(
                expanded_row_idx=None,
                topk_ids=None,
                lora_context=SimpleNamespace(
                    use_ep=True,
                    top_k=2,
                    local_num_experts=8,
                    punica_wrapper=SimpleNamespace(token_lora_indices=torch.zeros(64, dtype=torch.long)),
                    adapter_enabled=torch.ones(3, dtype=torch.int32),
                    w13_lora_a_stacked=(torch.empty(2, 8, 4, 32),),
                    w13_lora_b_stacked=(torch.empty(2, 8, 32, 4),),
                ),
            ),
        ),
    ],
)
def test_dynamic_int8_lora_injects_at_float_boundaries(comm_type, mlp_input) -> None:
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.randn(2, 6, dtype=torch.bfloat16)
    activated = torch.randn(2, 3, dtype=torch.bfloat16)
    quantized_activated = torch.ones(2, 3, dtype=torch.int8)
    activated_scale = torch.ones(2)
    down_out = torch.randn(2, 4, dtype=torch.bfloat16)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    event = object()
    stream = Mock(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(
            f"{QUANT_MOE}.DeviceOperator.npu_dynamic_quant",
            side_effect=[(quantized_input, input_scale), (quantized_activated, activated_scale)],
        ) as dynamic_quant,
        patch(
            f"{QUANT_MOE}.torch_npu.npu_grouped_matmul",
            return_value=[gate_up_out],
            create=True,
        ) as gmm1,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as gmm2,
        patch(
            "vllm_ascend.lora.fused_moe._build_combined_lora_idx_allgather",
            return_value=routing[0],
        ) as build_combined,
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_all2all", return_value=routing) as recover_all2all,
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None) as apply_w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as apply_w2,
        patch(f"{MOE_MLP}.get_ascend_config", return_value=SimpleNamespace(multistream_overlap_shared_expert=True)),
        patch("torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = comm_type
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is down_out
    assert output_event is event
    assert dynamic_quant.call_count == 2
    assert dynamic_quant.call_args_list[0].kwargs["hidden_states"] is mlp_input.hidden_states
    assert dynamic_quant.call_args_list[1].kwargs["hidden_states"] is activated
    assert gmm1.call_args.kwargs["x"][0] is quantized_input
    assert gmm2.call_args.kwargs["hidden_states"] is quantized_activated
    if comm_type == MoECommType.ALLGATHER:
        # single-pass merged builder; the recovery chain must not run
        build_combined.assert_called_once_with(
            mlp_input.lora_context,
            mlp_input.expanded_row_idx,
            mlp_input.topk_ids,
        )
        recover_all2all.assert_not_called()
        assert mlp_input.lora_context.combined_lora_idx is routing[0]
    else:
        recover_all2all.assert_called_once_with(
            mlp_input.lora_context,
            group_list=mlp_input.group_list,
        )
        build_combined.assert_not_called()
    apply_w13.assert_called_once_with(
        mlp_input.lora_context,
        gate_up_out=gate_up_out,
        hidden_states=mlp_input.hidden_states,
        lora_routing=None if comm_type == MoECommType.ALLGATHER else routing,
        group_list=mlp_input.group_list,
        group_list_type=mlp_input.group_list_type,
    )
    apply_w2.assert_called_once_with(
        mlp_input.lora_context,
        down_out=down_out,
        silu_out=activated,
        lora_routing=None if comm_type == MoECommType.ALLGATHER else routing,
        group_list=mlp_input.group_list,
        group_list_type=mlp_input.group_list_type,
    )


@pytest.mark.parametrize(
    ("comm_type", "mlp_input", "message"),
    [
        (MoECommType.FUSED_MC2, _make_input(), "AllGather TP"),
        (MoECommType.ALLGATHER, _make_input(dynamic_eplb=True), "dynamic EPLB"),
    ],
)
def test_dynamic_int8_lora_rejects_unsupported_modes(comm_type, mlp_input, message) -> None:
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = comm_type
        with pytest.raises(NotImplementedError, match=message):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


def test_dynamic_int8_all2all_lora_handles_empty_ep_rank() -> None:
    mlp_input = _make_input(
        hidden_states=torch.empty(0, 4, dtype=torch.bfloat16),
        group_list=torch.zeros(2, dtype=torch.int64),
        expanded_row_idx=None,
        topk_ids=None,
        lora_context=SimpleNamespace(use_ep=True),
    )

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(f"{MOE_MLP}.get_ascend_config", return_value=SimpleNamespace(multistream_overlap_shared_expert=False)),
        patch(f"{QUANT_MOE}.DeviceOperator.npu_dynamic_quant") as dynamic_quant,
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLTOALL
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is mlp_input.hidden_states
    assert output_event is None
    dynamic_quant.assert_not_called()


def test_registered_backend_requires_float_input() -> None:
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    validate_quant_moe_lora_activation_input(
        quant_type=QuantType.W8A8,
        hidden_states=hidden_states,
        dynamic_scale=None,
    )
    with pytest.raises(NotImplementedError, match="unquantized activations"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W8A8,
            hidden_states=hidden_states.to(torch.int8),
            dynamic_scale=torch.ones(2),
        )


def test_unregistered_quantized_moe_lora_fails_fast() -> None:
    with pytest.raises(NotImplementedError, match="no implementation registered"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W4A16,
            hidden_states=torch.randn(2, 4),
            dynamic_scale=None,
        )


def _make_w4a8_input(**overrides) -> MoEMlpComputeInput:
    overrides.setdefault("layer", SimpleNamespace())
    return _make_input(quant=MoEQuantParams(quant_type=QuantType.W4A8, is_per_channel_weight=True), **overrides)


def _make_w4a8_method(**weight_overrides) -> Mock:
    weights = dict(
        w1=[torch.ones(1, 4, 3, dtype=torch.int32)],
        w2=[torch.ones(1, 3, 2, dtype=torch.int32)],
        w1_scale=[torch.ones(1, 6)],
        w2_scale=[torch.ones(1, 4)],
        w1_scale_bias=[torch.ones(1, 6)],
        w2_scale_bias=[torch.ones(1, 4)],
    )
    weights.update(weight_overrides)
    qm = Mock()
    qm.get_mlp_weights.return_value = MoEWeights(**weights)
    qm.get_mlp_group_list.return_value = (torch.tensor([1, 1], dtype=torch.int64), 1)
    return qm


def test_w4a8_lora_injects_boundaries_and_ep_routing() -> None:
    q_in, s_in = torch.ones(2, 4, dtype=torch.int8), torch.ones(2)
    q_act, s_act = torch.ones(2, 3, dtype=torch.int8), torch.ones(2)
    gate_up, act, down = (
        torch.randn(2, 6, dtype=torch.bfloat16),
        torch.randn(2, 3, dtype=torch.bfloat16),
        torch.randn(2, 4, dtype=torch.bfloat16),
    )
    routing, event = (torch.tensor([0, 1]), torch.tensor([0, 1])), object()
    stream = Mock(record_event=Mock(return_value=event))
    base_gate_up = gate_up.clone()
    delta = torch.ones_like(gate_up)
    mlp_input, quant_method = _make_w4a8_input(), _make_w4a8_method()
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        patch.object(DeviceOperator, "npu_dynamic_quant", side_effect=[(q_in, s_in), (q_act, s_act)]) as dq,
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", side_effect=[[gate_up], [down]], create=True) as gmm,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=act),
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=delta) as w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as w2,
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        output, out_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=quant_method)
    torch.testing.assert_close(gate_up, base_gate_up + delta)
    assert output is down and out_event is event and dq.call_count == 2
    weights, gmm1, gmm2 = (
        quant_method.get_mlp_weights.return_value,
        gmm.call_args_list[0].kwargs,
        gmm.call_args_list[1].kwargs,
    )
    assert (
        gmm1["weight"] is weights.w1
        and gmm1["bias"] is weights.w1_scale_bias
        and gmm1["x"][0] is q_in
        and gmm1["per_token_scale"][0] is s_in
    )
    assert gmm1["scale"][0].shape == (1, 1, 6) and gmm1["scale"][0].dtype == weights.w2_scale[0].dtype
    assert (
        gmm2["weight"] is weights.w2
        and gmm2["bias"] is weights.w2_scale_bias
        and gmm2["x"][0] is q_act
        and gmm2["scale"][0].shape == (1, 4)
    )
    w13.assert_called_once_with(
        mlp_input.lora_context, gate_up_out=gate_up, hidden_states=mlp_input.hidden_states, lora_routing=routing
    )
    w2.assert_called_once_with(mlp_input.lora_context, down_out=down, silu_out=act, lora_routing=routing)

    ep_ctx = SimpleNamespace(
        use_ep=True,
        ep_rank=1,
        local_num_experts=2,
        top_k=1,
        replicated_batch=True,
        gathered_lora_indices=torch.tensor([-1, 0], dtype=torch.long),
    )
    ep_in = _make_w4a8_input(
        hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
        expanded_row_idx=torch.tensor([-1, 0], dtype=torch.int32),
        topk_ids=torch.tensor([[0], [3]], dtype=torch.int32),
        lora_context=ep_ctx,
    )
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        patch.object(DeviceOperator, "npu_dynamic_quant", side_effect=[(q_in, s_in), (q_act, s_act)]) as ep_dq,
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", side_effect=[[gate_up], [down]], create=True) as ep_gmm,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=act),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None) as ep_w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as ep_w2,
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        assert quant_apply_mlp_with_moe_lora(mlp_compute_input=ep_in, quant_method=quant_method)[0] is down
        e_rows, l_rows = ep_w13.call_args.kwargs["lora_routing"]
        assert (
            int(e_rows[0]) == 1
            and l_rows.tolist() == [0, -1]
            and ep_w2.call_args.kwargs["lora_routing"][1].tolist() == [0, -1]
        )
        ep_dq.side_effect, ep_gmm.side_effect, ep_ctx.replicated_batch = [(q_in, s_in)], [[gate_up]], False
        with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=ep_in, quant_method=quant_method)


@pytest.mark.parametrize(
    ("mlp_input", "quant_method", "exc", "match"),
    [
        (
            _make_input(
                quant=MoEQuantParams(quant_type=QuantType.W4A8, is_per_channel_weight=False), layer=SimpleNamespace()
            ),
            _make_w4a8_method(),
            ValueError,
            "per-channel",
        ),
        (_make_w4a8_input(), None, NotImplementedError, "quantization method"),
        (_make_w4a8_input(layer=None), _make_w4a8_method(), AssertionError, "routed-expert layer"),
        (
            _make_w4a8_input(),
            _make_w4a8_method(
                w1=[torch.ones(1, 4, 3, dtype=torch.int32)] * 2,
                w2=[torch.ones(1, 3, 2, dtype=torch.int32)] * 2,
                w1_scale=[torch.ones(1, 6)] * 2,
                w2_scale=[torch.ones(1, 4)] * 2,
            ),
            NotImplementedError,
            "per-expert tensor lists",
        ),
    ],
)
def test_w4a8_lora_rejects_invalid_inputs(mlp_input, quant_method, exc, match) -> None:
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        pytest.raises(exc, match=match),
    ):
        quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=quant_method)


def test_w4a8_all2all_empty_rank_situ_and_method_apply() -> None:
    lora_ctx = SimpleNamespace(
        use_ep=True,
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.empty((0,), dtype=torch.long),
    )
    mlp_in = _make_w4a8_input(
        hidden_states=torch.empty(0, 4, dtype=torch.bfloat16),
        group_list=torch.zeros(2, dtype=torch.int64),
        expanded_row_idx=None,
        topk_ids=None,
        lora_context=lora_ctx,
    )
    event = object()
    stream = SimpleNamespace(record_event=Mock(return_value=event))
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLTOALL)),
        patch(f"{QUANT_MOE}.DeviceOperator.npu_dynamic_quant") as dq,
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        out, out_evt = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_in, quant_method=_make_w4a8_method())
    assert out is mlp_in.hidden_states and out_evt is event and not hasattr(lora_ctx, "exchanged_lora_indices")
    stream.record_event.assert_called_once_with()
    dq.assert_not_called()

    gate_up = torch.randn(2, 8)
    g, u = gate_up.chunk(2, dim=-1)
    torch.testing.assert_close(
        _apply_moe_activation(
            gate_up, MoEActivation.SITU, 0.0, 1.0, 0.0, activation_situ_beta=4.0, activation_situ_linear_beta=25.0
        ),
        (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(u / 25.0)),
    )

    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod

    method = AscendW4A8DynamicFusedMoEMethod.__new__(AscendW4A8DynamicFusedMoEMethod)
    method.use_expert_weight_list, method.is_per_channel_weight = False, True
    sentinel_ctx, comm = object(), Mock(fused_experts=Mock(return_value="done"))
    layer = SimpleNamespace(
        ascend_expert_map=None,
        global_redundant_expert_num=0,
        ascend_mc2_mask=None,
        apply_router_weight_on_input=False,
        ascend_pertoken_scale=None,
        activation="silu",
        _ascend_moe_lora_context=sentinel_ctx,
    )
    with (
        patch("vllm_ascend.quantization.methods.w4a8.w4a8._EXTRA_CTX", SimpleNamespace(moe_comm_method=comm)),
        patch("vllm_ascend.quantization.methods.w4a8.w4a8.build_fused_experts_input", return_value="built") as build,
    ):
        assert (
            method.apply(cast(Any, layer), torch.randn(2, 4), torch.ones(2, 1), torch.zeros(2, 1), None, None) == "done"
        )
    assert build.call_args.kwargs["lora_context"] is sentinel_ctx and comm.fused_experts.call_args.kwargs == dict(
        fused_experts_input="built", quant_method=method
    )


@pytest.mark.parametrize("quant_type", [QuantType.W8A8, QuantType.W4A8])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("is_empty", [False, True])
def test_quant_moe_lora_honors_maybe_record_event_setting(
    quant_type: QuantType,
    overlap: bool,
    is_empty: bool,
) -> None:
    hidden_states = torch.empty(0, 4, dtype=torch.bfloat16) if is_empty else torch.randn(2, 4, dtype=torch.bfloat16)
    lora_ctx = SimpleNamespace(
        use_ep=is_empty,
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.tensor([0]),
        gathered_lora_indices=torch.tensor([0]),
    )
    if quant_type == QuantType.W4A8:
        mlp_input = _make_w4a8_input(hidden_states=hidden_states, lora_context=lora_ctx)
        quant_method = _make_w4a8_method()
    else:
        mlp_input = _make_input(hidden_states=hidden_states, lora_context=lora_ctx)
        quant_method = None

    event = object()
    stream = Mock(record_event=Mock(return_value=event))
    gate_up = torch.randn(2, 6, dtype=torch.bfloat16)
    act = torch.randn(2, 3, dtype=torch.bfloat16)
    down = torch.randn(2, 4, dtype=torch.bfloat16)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=overlap),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[
                (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
            ],
        ),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", side_effect=[[gate_up], [down]], create=True),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down),
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=act),
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing),
        patch("vllm_ascend.lora.fused_moe._build_combined_lora_idx_allgather", return_value=routing[0]),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None),
        patch(f"{QUANT_MOE}.moe_lora_apply_w2"),
    ):
        _, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=quant_method)

    if overlap:
        assert output_event is event
        stream.record_event.assert_called_once_with()
    else:
        assert output_event is None
        stream.record_event.assert_not_called()
    if is_empty:
        for field in ("split_lora_indices", "permuted_lora_indices", "exchanged_lora_indices", "gathered_lora_indices"):
            assert not hasattr(lora_ctx, field)


@pytest.mark.parametrize(("fully_sharded", "variant"), [(False, "delta"), (True, "phase")])
def test_w8a8_overlap_keeps_supported_decode_layouts(fully_sharded, variant):
    dtype = torch.bfloat16
    weights = (torch.empty((1, 1, 4, 4), dtype=dtype),)
    ctx = SimpleNamespace(
        punica_wrapper=SimpleNamespace(_use_moe_gmm_cpu=torch.tensor(False)),
        w13_lora_a_stacked=weights,
        w13_lora_b_stacked=weights,
        w2_lora_a_stacked=weights,
        w2_lora_b_stacked=weights,
        fully_sharded=fully_sharded,
    )
    with patch(f"{QUANT_MOE}.envs.VLLM_ASCEND_LORA_MOE_OVERLAP", True):
        assert _lora_overlap_eligible(ctx, MoECommType.ALLGATHER, dtype, dtype) == variant
        ctx.punica_wrapper._use_native_moe_ops = False
        assert _lora_overlap_eligible(ctx, MoECommType.ALLGATHER, dtype, dtype) is None
        ctx.punica_wrapper._use_native_moe_ops = True
        ctx.enable_moe_shared_loras = True
        assert _lora_overlap_eligible(ctx, MoECommType.ALLGATHER, dtype, dtype) is None
        ctx.enable_moe_shared_loras = False
        ctx.w13_lora_b_stacked = (weights[0].float(),)
        assert _lora_overlap_eligible(ctx, MoECommType.ALLGATHER, dtype, dtype) is None


@pytest.mark.parametrize("activation", [MoEActivation.SITU, "situ"])
def test_situ_uses_its_own_w13_epilogue(activation):
    assert not _fused_w13_epilogue_eligible(_make_input(activation=activation), None, torch.empty(2, 128))
