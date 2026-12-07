# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import re
from dataclasses import replace

from vllm.model_executor.models.utils import WeightsMapper


def deepseek_lora_mapper(mapper: WeightsMapper) -> WeightsMapper:
    """Keep stacked experts.w1/w2/w3 intact while mapping individual projections."""
    substr = dict(mapper.orig_to_new_substr)
    regex = dict(mapper.orig_to_new_regex)
    for key, projection in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
        substr.pop(f".{key}.", None)
        regex[re.compile(rf"(?<!\bexperts)\.{key}(?=\.|$)")] = f".{projection}"
    return replace(mapper, orig_to_new_regex=regex, orig_to_new_substr=substr)


def deepseek_vl_lora_mapper() -> WeightsMapper:
    return deepseek_lora_mapper(
        WeightsMapper(
            orig_to_new_substr={".attn.": ".self_attn.", ".ffn.": ".mlp."},
            orig_to_new_prefix={
                "layers.": "language_model.model.layers.",
                "model.layers.": "language_model.model.layers.",
                "hc_head": "language_model.model.hc_head",
                "model.hc_head": "language_model.model.hc_head",
                "embed_tokens.": "language_model.model.embed_tokens.",
                "model.embed_tokens.": "language_model.model.embed_tokens.",
                "embed.": "language_model.model.embed_tokens.",
                "model.embed.": "language_model.model.embed_tokens.",
                "lm_head.": "language_model.lm_head.",
                "model.lm_head.": "language_model.lm_head.",
                "head.": "language_model.lm_head.",
                "model.head.": "language_model.lm_head.",
            },
        )
    )
