# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-driven RWKV-7S training configurations."""

from megatron.bridge.recipes.rwkv7s.rwkv7s import (
    RWKV7SRouterBiasCallback,
    rwkv7s_8gpu_pro6000_config,
    rwkv7s_peft_config,
    rwkv7s_pretrain_config,
    rwkv7s_sso_param_group,
)


__all__ = [
    "RWKV7SRouterBiasCallback",
    "rwkv7s_8gpu_pro6000_config",
    "rwkv7s_peft_config",
    "rwkv7s_pretrain_config",
    "rwkv7s_sso_param_group",
]
