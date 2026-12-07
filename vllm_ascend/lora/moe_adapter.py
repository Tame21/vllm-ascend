# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pack partial routed-expert adapters for the v0.30 LoRA manager."""

from functools import wraps

from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA


def _pack_partial_experts(manager, adapter, module_name, names, local_names):
    local = [adapter.get_lora(name) for name in local_names]
    first = next((i for i, weight in enumerate(local) if weight is not None), None)
    if first is None:
        # The tensorizer format can contain only remote experts on this rank.
        if len(local_names) < len(names):
            for name in names:
                adapter.loras.pop(name, None)
        return
    if all(weight is not None for weight in local):
        return

    source = local[first]
    assert source is not None
    if source.lora_a is None or source.lora_b is None:
        raise ValueError(f"Expert LoRA {local_names[first]} must provide both A and B weights.")
    # v0.30 orders gated experts as gate/down/up, and non-gated experts as
    # up/down. Down projects in the opposite direction to gate and up.
    stride = 2 if manager._is_non_gated_moe else 3
    first_is_down = first % stride == 1
    zeros = {}
    for i, weight in enumerate(local):
        if weight is not None:
            continue
        is_down = i % stride == 1
        if is_down not in zeros:
            in_dim, out_dim = source.lora_a.shape[1], source.lora_b.shape[0]
            if is_down != first_is_down:
                in_dim, out_dim = out_dim, in_dim
            zeros[is_down] = LoRALayerWeights(
                local_names[i],
                source.rank,
                source.lora_alpha,
                source.lora_a.new_zeros((source.rank, in_dim)),
                source.lora_b.new_zeros((out_dim, source.rank)),
                scaling=source.scaling,
            )
        local[i] = zeros[is_down]

    if manager._is_non_gated_moe:
        local = manager._pad_lora_pairs_to_triplets(local)
    adapter.loras[module_name] = PackedLoRALayerWeights.pack_moe(
        local, module_name, is_non_gated_moe=manager._is_non_gated_moe
    )
    for name in names:
        adapter.loras.pop(name, None)


def install_moe_lora_pack_compat(adapter_manager) -> None:
    """Keep the core manager's registration, slicing and activation on every EP rank."""
    original = getattr(adapter_manager, "_create_merged_loras_inplace", None)
    if not callable(original) or getattr(original, "_ascend_partial_experts", False) is True:
        return
    routed = {
        name: subkeys
        for name, subkeys in (getattr(adapter_manager, "packed_modules", {}) or {}).items()
        if isinstance(adapter_manager.modules.get(name), AscendFusedMoEWithLoRA)
        and not isinstance(adapter_manager.modules[name], AscendFusedMoE3DWithLoRA)
    }
    if not routed:
        return
    shared = adapter_manager._enable_moe_shared_loras
    local_names = {
        name: subkeys if shared else adapter_manager._restrict_to_local_experts(name, subkeys)
        for name, subkeys in routed.items()
    }

    @wraps(original)
    def merge(adapter: LoRAModel) -> None:
        # Dense-only adapters need no per-expert lookups. The loader has
        # already mapped checkpoint keys onto canonical module paths.
        touched = {key.partition(".experts.")[0] + ".experts" for key in adapter.loras if ".experts." in key}
        for name in routed.keys() & touched:
            subkeys = routed[name]
            if shared:
                # These three keys represent stacked factors over all experts.
                # The core's per-expert name slicing can mistake them for three
                # individual experts when global_num_experts divides three.
                weights = [adapter.get_lora(key) for key in subkeys]
                if any(weight is not None for weight in weights):
                    adapter.loras[name] = PackedLoRALayerWeights.pack_moe_stacked(weights, name)
                    for key in subkeys:
                        adapter.loras.pop(key, None)
            else:
                _pack_partial_experts(adapter_manager, adapter, name, subkeys, local_names[name])
        if not adapter.loras and adapter_manager.moe_ep_load_spec is not None:
            # An expert-only adapter can have no resident tensors after EP
            # filtering. Core activation still owns a slot and calls reset_lora
            # for each layer, participating in the same collectives as its peers.
            return
        original(adapter)

    merge._ascend_partial_experts = True
    adapter_manager._create_merged_loras_inplace = merge
