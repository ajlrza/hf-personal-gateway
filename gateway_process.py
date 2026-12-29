from dataclasses import dataclass

import torch, gc

from typing import Literal

from transformers import (
    AutoModel, 
    AutoTokenizer, 
    GenerationConfig, 
)

import catalog

from catalog_manager import ModelConfig, CatalogRuntime, CatalogChecker

from gateway import PromptPayload

from collections.abc import Callable

from functools import partial

@dataclass(slots=True)
class BroadcastModelReply:
    reply: str

@dataclass(slots=True)
class BroadcastConfigReply:
    reply: Literal["GOOD", "RISKY", "NOT GOOD"]

@dataclass(slots=True)
class DeviceStat:
    prev_gpu_util: int
    curr_gpu_util: int

@dataclass(slots=True)
class GPUSnapshot:
    curr_mean_util: int 
    curr_max_util: tuple[str, int]
    prev_mean_util: int
    prev_max_util: tuple[str, int]

gpu_devices: dict[str, DeviceStat] = {}
gpu_util_snapshot: GPUSnapshot = GPUSnapshot(
    curr_mean_util=0, 
    curr_max_util=(),
    prev_mean_util=0,
    prev_max_util=()
)

auto_flag = False
offload_flag = False

# ------------------------------------------------------------

def _memory_cleaner(to_clean: list) -> None:

    if len(to_clean) > 1:
        for object in to_clean:
            del object

    del to_clean[0]

    torch.cuda.empty_cache()

    return

def _gpu_manage(gpu_snapshot: GPUSnapshot) -> None:

    if (gpu_snapshot.prev_mean_util < gpu_snapshot.curr_mean_util):
        print("The mean GPU usage is higher than usual, switching to auto device..")
        global auto_flag
        auto_flag = True

    elif (gpu_snapshot.prev_max_util < gpu_snapshot.curr_max_util):
       print("The max GPU usage is higher than usual, offloading..")
       global offloaded_flag
       offloaded_flag = True

    return      

def _gpu_check() -> None:

    global gpu_util_snapshot
    global gpu_devices

    gpu_util_snapshot.prev_mean_util = gpu_util_snapshot.curr_mean_util
    gpu_util_snapshot.prev_max_util = gpu_util_snapshot.curr_max_util

    gpu_mem_utils = []

    for i in range(torch.cuda.device_count()):

        device_name: str = torch.cuda.get_device_name(i)

        if (device_name not in gpu_devices):

            gpu_devices[device_name] = DeviceStat(
                prev_gpu_util=0,
                curr_gpu_util=0
            )

        free_mem, total_mem = torch.cuda.mem_get_info(i)
        used_mem: int = total_mem - free_mem

        gpu_devices[device_name].prev_gpu_util = gpu_devices[device_name].curr_gpu_util

        gpu_devices[device_name].curr_gpu_util = used_mem

        gpu_mem_utils.append(used_mem)

    gpu_util_snapshot.prev_mean_util = gpu_util_snapshot.curr_mean_util
    gpu_util_snapshot.curr_mean_util = sum(gpu_mem_utils) / len(gpu_mem_utils)
    
    iter_curr_max: tuple[str, int] = ()
    iter_prev_max: int = 0

    for device, util in gpu_devices.items():

        iter_max = max(util, iter_prev_max)

        if (iter_max == util):
            iter_curr_max = (device, util)

        iter_prev_max = iter_curr_max[1]
    
    return _gpu_manage(gpu_util_snapshot)

def PipelineWrapper(
    model: AutoModel, 
    tokenizer: AutoTokenizer, 
    chat: dict[str, any],
    ) -> str:

    _gpu_check()

    if auto_flag:
        runtime_weights = CatalogPull()
        
        for automodel, autotokenizer in runtime_weights.items():
            
            del automodel
            del autotokenizer
            
        torch.empty.cuda.cache()
        gc.collect()

        model = LoadModel(AutoModel.config._name_or_path, auto)

    tokens = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        return_tensors="pt",
    ).to("cuda")

    with torch.inference_mode():

        outputs = model.generate(
            **tokens,
            cache_implementation = "offloaded" if offload_flag else None
        )

        return tokenizer.decode(outputs[0][tokens["input_ids"].shape[-1]:])

def LoadModel(model_id: str, auto_already=False) -> tuple[PreTrainedModel, TokenizerBackend]:

    if (CatalogChecker(model_id) and not auto_already):
        print("Model is already in memory")
        return

   # Check current GPU VRAM before a load

    if not auto_already:
      _gpu_check()

    model: AutoModel = AutoModel.from_pretrained(model_id, device="auto" if auto_flag else "cuda:0")
    tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_id)

    return (model, tokenizer)

def RoutePrompt(config: ModelConfig, payload: PromptPayload) -> str:

    loaded: tuple | None = LoadModel(config)

    if loaded is None:
        model_runtime = CatalogPull(config.model_id)
        return PipelineWrapper(model_runtime.automodel, model_runtime.autotokenizer, payload.Inputs)

    return PipelineWrapper(model, tokenizer, payload.Inputs)

def Evaluate(config: ModelConfig, prompt: PromptPayload, tokens_length: int = None) -> BroadcastConfigReply:

    max_new_tokens = None
    input_tokens = None

    if (tokens_length):

        window_ratio = config.context_window / tokens_length
        print(f"Context window: {config.context_window}, Context window ratio: {window_ratio}")

        if window_ratio < 0.50:
            return BroadcastConfigReply(reply="GOOD")
        elif window_ratio < 0.75 and window_ratio > 0.50:
            return BroadcastConfigReply(reply="RISKY")
        elif window_ratio > 0.75:
            return BroadcastConfigReply(reply="NOT GOOD")

    try:
        gen_config = GenerationConfig.from_pretrained(config.model)
        max_new_tokens = gen_config.max_new_tokens or None

        if (max_new_tokens is None):
            tokenizer = AutoTokenizer.from_pretrained(config.model)
            input_tokens = tokenizer.apply_chat_template(
                messages=prompt.Payload,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False
            )

    except OSError:

        tokenizer = AutoTokenizer.from_pretrained(config.model)
        input_tokens = tokenizer.apply_chat_template(
            messages=prompt.Payload,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False
        )

    window_ratio = config.context_window / ((input_tokens or 0) + (max_new_tokens or 0))
    print(f"Context window: {config.context_window}, Output budget: {max_new_tokens if max_new_tokens else input_tokens}, Context window ratio: {window_ratio}")
            
    if window_ratio < 0.50:
        return BroadcastConfigReply(reply="GOOD")
    elif window_ratio < 0.75 and window_ratio > 0.50:
        return BroadcastConfigReply(reply="RISKY")
    elif window_ratio > 0.75:
        return BroadcastConfigReply(reply="NOT GOOD")
