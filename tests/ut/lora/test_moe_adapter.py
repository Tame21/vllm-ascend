# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import LoRAConfig
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import WorkerLoRAManager

from vllm_ascend.lora.fused_moe import AscendFusedMoEWithLoRA
from vllm_ascend.lora.moe_adapter import install_moe_lora_pack_compat
from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM

EXPERTS = "model.layers.0.mlp.experts"
RAW = "base_model.model.layers.0.ffn.experts"
HIDDEN, INTERMEDIATE, RANK = 4, 6, 2


def load_and_activate(tmp_path, pairs, rank, *, experts=4, local=2, shared=False, mixed=False):
    """Use the actual v0.30 disk loader, register/merge and slot-copy paths."""
    config = LoRAConfig(
        max_loras=1,
        max_lora_rank=8,
        lora_dtype=torch.float32,
        enable_moe_shared_loras=shared,
        enable_mixed_moe_lora_format=mixed,
    )
    base = torch.nn.Module()
    base.register_buffer("weight", torch.empty(0))
    base.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        num_local_experts=local,
        num_experts=experts,
        hidden_dim=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        moe_parallel_config=SimpleNamespace(ep_rank=rank, use_ep=True, tp_size=1, tp_rank=0),
    )
    with patch("vllm_ascend.lora.fused_moe.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)):
        layer = AscendFusedMoEWithLoRA(base)
    layer.create_lora_weights(1, config)
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.model = SimpleNamespace(
        hf_to_vllm_mapper=AscendDeepseekV4ForCausalLM.build_lora_weights_mapper(),
        config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
    )
    manager.lora_config = config
    manager.modules = {EXPERTS: layer}
    manager.supported_lora_modules = ["experts"]
    if shared:
        keys = ["experts.w1", "experts.w2", "experts.w3"]
    else:
        keys = [f"experts.{i}.{p}" for i in range(experts) for p in ("gate_proj", "down_proj", "up_proj")]
    manager.packed_modules_mapping = {"experts": keys}
    manager.packed_modules = {EXPERTS: [f"model.layers.0.mlp.{key}" for key in keys]}
    manager.is_pooling_model = False
    manager._is_non_gated_moe = False
    manager._enable_mixed_moe_lora_format = mixed
    manager._enable_moe_shared_loras = shared
    manager._use_ep = manager._is_moe = True
    manager.moe_ep_load_spec = manager._build_moe_ep_load_spec()
    manager.lora_index_to_id = [None]
    manager._registered_adapters = {}
    manager._active_adapters = {}
    install_moe_lora_pack_compat(manager)
    install_moe_lora_pack_compat(manager)

    tensors = {f"{k}.lora_{ab}.weight": tensor for k, pair in pairs.items() for ab, tensor in zip(("A", "B"), pair)}
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": RANK, "lora_alpha": 2 * RANK, "target_modules": keys})
    )
    worker = WorkerLoRAManager.__new__(WorkerLoRAManager)
    worker._adapter_manager = manager
    worker._lora_model_cls = LoRAModel
    worker.max_position_embeddings = 32
    worker.lora_config = config
    worker.vocab_size = 32
    adapter = worker._load_adapter(LoRARequest("adapter", 1, str(tmp_path), is_3d_lora_weight=mixed))
    assert manager.add_adapter(adapter)
    assert manager.activate_adapter(adapter.id)
    assert manager.lora_index_to_id == [adapter.id]
    return adapter, layer


@pytest.mark.parametrize("projection", ["w1", "w2", "w3"])
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_partial_expert_adapter(tmp_path, projection, ep_rank):
    in_size, out_size = (INTERMEDIATE, HIDDEN) if projection == "w2" else (HIDDEN, INTERMEDIATE)
    factors = torch.ones(RANK, in_size), torch.full((out_size, RANK), 3.0)
    adapter, layer = load_and_activate(tmp_path, {f"{RAW}.1.{projection}": factors}, ep_rank)
    if ep_rank == 1:
        assert not adapter.loras
        assert not layer.adapter_enabled[0]
        return
    weights = adapter.loras[EXPERTS]
    for i, (a, b) in enumerate(zip(weights.lora_a, weights.lora_b), start=1):
        dims = (INTERMEDIATE, HIDDEN) if i == 2 else (HIDDEN, INTERMEDIATE)
        assert a.shape == (2, RANK, dims[0])
        assert b.shape == (2, dims[1], RANK)
        assert not torch.count_nonzero(a[0]) and not torch.count_nonzero(b[0])
        torch.testing.assert_close(a[1], torch.full_like(a[1], float(projection == f"w{i}")))
        torch.testing.assert_close(b[1], torch.full_like(b[1], 6.0 * (projection == f"w{i}")))
    assert layer.adapter_enabled[0]


def test_stacked_shared_factors_keep_expert_axis(tmp_path):
    # Three global experts exercises the ambiguous three-key packed layout.
    e = 3
    pairs = {
        f"{RAW}.w1": (torch.ones(1, RANK, HIDDEN), torch.full((e, INTERMEDIATE, RANK), 2.0)),
        f"{RAW}.w2": (torch.ones(e, RANK, INTERMEDIATE), torch.full((1, HIDDEN, RANK), 3.0)),
        f"{RAW}.w3": (torch.ones(1, RANK, HIDDEN), torch.full((e, INTERMEDIATE, RANK), 4.0)),
    }
    adapter, layer = load_and_activate(tmp_path, pairs, 2, experts=e, local=1, shared=True)
    assert set(adapter.loras) == {EXPERTS}
    assert layer.adapter_enabled[0]
    torch.testing.assert_close(layer.w2_lora_b_stacked[0][0, 0, :, :RANK], torch.full((HIDDEN, RANK), 6.0))


def test_fused_3d_mixed_adapter_uses_core_conversion(tmp_path):
    e = 4
    pairs = {
        f"{RAW}.base_layer": (torch.ones(RANK * e, HIDDEN), torch.full((2 * INTERMEDIATE, RANK * e), 2.0)),
        RAW: (torch.ones(RANK * e, INTERMEDIATE), torch.full((HIDDEN, RANK * e), 3.0)),
    }
    adapter, layer = load_and_activate(tmp_path, pairs, 1, mixed=True)
    assert set(adapter.loras) == {EXPERTS}
    assert layer.adapter_enabled[0]
    a = adapter.loras[EXPERTS].lora_a
    assert a[0].shape == (2, RANK, HIDDEN) and a[1].shape == (2, RANK, INTERMEDIATE)
    torch.testing.assert_close(a[0], a[2])
    for b, v in zip(adapter.loras[EXPERTS].lora_b, [4.0, 6.0, 4.0]):
        torch.testing.assert_close(b, torch.full_like(b, v))
