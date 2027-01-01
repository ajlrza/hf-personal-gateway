from dataclasses import dataclass, asdict

from typing import Literal

from pathlib import Path

import argparse, datetime, os, orjson

from transformers import (
    AutoModel, 
    AutoTokenizer, 
)

import catalog

@dataclass(slots=True)
class ModelConfig:
    model: str
    context_window: int
    last_update: datetime.datetime | str

@dataclass(slots=True)
class FallbackModelConfig:
    general_model_config: ModelConfig
    fallback_use_count: int
    fallback_on_behalf_of: ModelConfig | dict[str, ModelConfig]

@dataclass(slots=True)
class RuntimeModel:
    automodel: AutoModel
    autotokenizer: AutoTokenizer 

CONFIG_ARGS: set[str] = {
    "model",
    "last_update",
    "context_window",
}

CATALOG_JSON_PATH = Path(__file__).resolve().parent / "catalog.json"

# --------------------------------------------------------------------------------------------------------------


def UpdateJSON(model_api_config: ModelConfig) -> None:

    dictionified_config = asdict(model_api_config)

    if os.path.exists(CATALOG_JSON_PATH):

        data = None

        with open(CATALOG_JSON_PATH, "r", encoding="utf-8") as file:
            print(f"Catalog JSON opened at {CATALOG_JSON_PATH}")
            data = orjson.loads(file.read())
            
        data[model_api_config.model] = dictionified_config
        print(f"{model_api_config.model}'s configuration appended at {CATALOG_JSON_PATH}")

        with open(CATALOG_JSON_PATH, "wb") as catalog_json:
            catalog_json.write(orjson.dumps(data, option=orjson.OPT_INDENT_2))
            print(f"{model_api_config.model}'s configuration successfully updated.")
    else:
        with open(CATALOG_JSON_PATH, "wb") as catalog_json:
            data = {model_api_config.model: dictionified_config}
            catalog_json.write(orjson.dumps(data, option=orjson.OPT_INDENT_2))
            print(f"{model_api_config.model}'s configuration successfully updated.")

def _build_parser(is_update: bool = False, bulk_arg: bool = False) -> argparse.ArgumentParser:
    
    ap = argparse.ArgumentParser()
    nargs = "?" if is_update else None

    if bulk_arg:
        ap.add_argument("--model", dest="model", type=list, required=True)
        ap.add_argument("--last_update", dest="last_update", nargs=nargs, type=list, default=str(int(datetime.datetime.now().timestamp())))
        ap.add_argument("--window", dest="context_window", nargs=nargs, type=list, default=0)     

    ap.add_argument("--model", dest="model", type=str, required=True)
    ap.add_argument("--last_update", dest="last_update", nargs=nargs, type=str, default=str(int(datetime.datetime.now().timestamp())))
    ap.add_argument("--window", dest="context_window", nargs=nargs, type=int, default=0)

    return ap

def ModelAPIRegister(arg_vals: list[str] | None = None, bulk: bool = False) -> None | Literal[False]:
    
    ap = _build_parser(is_update=False)
    args = ap.parse_args(arg_vals)

    if args.model in catalog.model_config_catalog_dict:
        print(f"{args.model}'s configuration already exists.")
        return False

    window_val: int | Literal["N/A"] = "N/A" if (not args.context_window or args.context_window < 1) else args.context_window

    config_to_reg = ModelConfig(
        model=None,
        last_update=None,
        context_window=None,
    )

    for arg_name in CONFIG_ARGS:

        arg_val = getattr(config_to_reg, arg_name)

        if isinstance(arg_val, str) and arg_val == "":
            print(f"Warning: {arg_name} contains an empty string value.")

        elif isinstance(arg_val, dict) and len(arg_val) == 0:
            print(f"Warning: {arg_name} contains zero key-value items.")

        elif isinstance(arg_val, int) and arg_val < 1:
            print(f"Warning: {arg_name} cannot be a zero or negative value.")

    catalog_dict: list[ModelConfig] = getattr(catalog, "model_config_catalog_list")

    catalog_dict.append(config_to_reg)
    catalog.model_config_catalog_dict[config_to_reg.model] = config_to_reg

    setattr(catalog, config_to_reg.model, config_to_reg)
    UpdateJSON(config_to_reg)

    if getattr(catalog, config_to_reg.model, None):
        print(f"{args.model}'s Configuration successfully registered!")

    else:
        print(f"{args.model}'s Configuration did not register.")
        return False

    print(f"{args.model}'s Configuration successfully registered.")
    return config_to_reg

def ModelAPIUpdate(arg_vals: list[str] | None = None, bulk: bool = False) -> None | Literal[False]:
    
    ap = _build_parser(is_update=True)
    args = ap.parse_args(arg_vals)

    if args.model not in catalog.model_config_catalog_dict:
        print(f"{args.model}'s configuration does not exist.")
        return False

    config_to_upd: ModelConfig = catalog.model_config_catalog_dict[args.model]

    for arg_name in CONFIG_ARGS:

        arg_val: str | orjson.loads | int | None = getattr(args, arg_name, None)

        if arg_val is None:
            continue

        elif isinstance(arg_val, str) and arg_val == "":
            print(f"Warning: {arg_name} contains an empty string value.")
            return False

        elif isinstance(arg_val, dict) and len(arg_val) == 0:
            print(f"Warning: {arg_name} contains zero key-value items.")
            return False

        elif isinstance(arg_val, int) and arg_val < 1:
            print(f"Warning: {arg_name} cannot be a zero or negative value.")
            return False

        setattr(config_to_upd, arg_name, arg_val)

    if args.context_window is not None:
        config_to_upd.context_window = "N/A" if args.context_window < 1 else args.context_window

    catalog.model_config_catalog_dict[config_to_upd.model] = config_to_upd

    setattr(catalog, config_to_upd.model, config_to_upd)

    UpdateJSON(config_to_upd)

    print(f"{args.model}'s configuration successfully updated!")
    return None

def ModelAPIFallback(arg_vals: list[str] | None = None, bulk: bool = False) -> None | Literal[False]:

    ap = _build_parser(is_update=False)
    args = ap.parse_args(arg_vals)

    if args.fallback_model in catalog.fallback_model_config_catalog_dict:
        print(f"{args.fallback_model}'s configuration as fallback model already exists.")
        return False

    unique_fallback_models: set = None

    if isinstance(args.fallback_model, list):

        unique_fallback_models = set(args.fallback_models) & set(catalog.fallback_model_config_catalog_list)

def CatalogChecker(model_name: str, fallback: bool = False) -> ModelConfig | Literal[False]:

    if fallback:
        return catalog.fallback_model_config_catalog_dict[model_name] if model_name in catalog.fallback_model_config_catalog_dict else False

    return catalog.model_config_catalog_dict[model_name] if model_name in catalog.model_config_catalog_dict else False

def CatalogPull(mode: Literal["list", "dict"], fallback: bool = False) -> list[ModelConfig] | dict[str, ModelConfig]:

    if fallback:
        return catalog.fallback_model_config_catalog_list if mode == "list" else catalog.fallback_model_config_catalog_dict

    return catalog.model_config_catalog_list if mode == "list" else catalog.model_config_catalog_dict

def CatalogRuntimeUpdate(model: str, automodel: AutoModel, autotokenizer: AutoTokenizer, fallback: bool = False):

    if not CatalogChecker(model):

       catalog.model_config_catalog_dict[model] = RuntimeModel(
           automodel=automodel, 
           autotokenizer=autotokenizer
       )

    else:

       catalog.model_config_catalog_dict[model] = (RuntimeModel(
           automodel=automodel, 
           autotokenizer=autotokenizer
       )
    )
    return

if __name__ == "__main__":
    main_ap = argparse.ArgumentParser()
    main_ap.add_argument("--manage", type=str, choices=["register", "update", "add_fallback"], required=True)
    main_ap.add_argument("--process", type=str, choices=["single", "bulk"], required=True)
    main_args, remaining = main_ap.parse_known_args()

    if main_args.manage == "register":
        ModelAPIRegister(remaining, bulk=True if main_args.process == "bulk" else False)
    elif main_args.manage == "update":
        ModelAPIUpdate(remaining, bulk=True if main_args.process == "bulk" else False)
    elif main_args.manage == "add_fallback":
        ModelAPIFallback(remaining, bulk=True if main_args.process == "bulk" else False)
