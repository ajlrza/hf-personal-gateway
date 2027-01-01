from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catalog_manager import ModelConfig

# Written to file during runtime
model_config_catalog_list: list[ModelConfig] = []

model_config_catalog_dict: dict[str, ModelConfig] = {}

fallback_model_config_catalog_list: list[ModelConfig] = []

fallback_model_config_catalog_dict: dict[str, ModelConfig] = {}
