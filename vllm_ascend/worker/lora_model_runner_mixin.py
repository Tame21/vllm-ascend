# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.config import VllmConfig
from vllm.lora.request import LoRARequest
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin


class AscendLoRAModelRunnerMixin(LoRAModelRunnerMixin):
    """Apply Ascend adapter validation to both NPU model runners."""

    def load_lora_model(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> torch.nn.Module:
        model = super().load_lora_model(model, vllm_config, device)
        if getattr(self, "lora_manager", None) is not None:
            from vllm_ascend.lora.utils import install_dp_moe_lora_load_guard

            install_dp_moe_lora_load_guard(self.lora_manager)
        return model

    def add_lora(self, lora_request: LoRARequest) -> bool:
        added = super().add_lora(lora_request)
        if added and getattr(self, "lora_manager", None) is not None:
            from vllm_ascend.lora.utils import is_lora_load_guard_installed, warn_unmatched_lora_modules

            if not is_lora_load_guard_installed(self.lora_manager):
                warn_unmatched_lora_modules(self.lora_manager, lora_request)
        return added
