from __future__ import annotations

from dataclasses import dataclass

import torch, gc

from typing import Literal, TYPE_CHECKING

from transformers import (
    AutoModel, 
    AutoModelForCausalLM,
    AutoTokenizer, 
    GenerationConfig, 
)

from catalog_manager import (
    ModelConfig,

    CatalogPull, 
    CatalogChecker,
)

if TYPE_CHECKING:
    from gateway import PromptPayload

# Last seen usage per device, shared by every load
GPU_DEVICES: dict[str, DeviceStat] = {}

@dataclass(slots=True)
class BroadcastModelReply:
    reply: str

@dataclass(slots=True)
class BroadcastConfigReply:
    reply: Literal["GOOD", "RISKY", "NOT GOOD"]

@dataclass(slots=True, kw_only=True)
class GPU:

    auto_flag: bool = False
    offload_flag: bool = False
    gpu_threshold: float
    gpu_snapshot: GPUSnapshot
    mean_spike: int
    max_spike: int

    def _gpu_manage(self, gpu_snapshot: GPUSnapshot) -> None:

        # Compare the previous mean GPU utilization against the current mean
        # Trigger cpu offloading if mean usage has increased against the configured threshold
        if gpu_snapshot.curr_mean_util >= self.gpu_threshold:

            if gpu_snapshot.prev_mean_util <= gpu_snapshot.curr_mean_util:
                self.mean_spike += 1

            print("The mean GPU usage is higher than usual, applying offloaded cache implementation..")
            self.offload_flag = True

        # Compare the previous peak GPU utilization against the current peak
        # Trigger auto device mapping if peak usage has increased against the configured threshold
        elif gpu_snapshot.curr_max_util[1] >= self.gpu_threshold:

            if gpu_snapshot.prev_max_util[1] <= gpu_snapshot.curr_max_util[1]:
                self.max_spike += 1

            print("The max GPU usage is higher than usual, switching to auto device mapping..")
            self.auto_flag = True

        return 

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

@dataclass(slots=True)
class ModelLoad:
    model: AutoModel
    tokenizer: AutoTokenizer
    snapshot: GPUSnapshot

# ------------------------------------------------------------

def _gpu_check(gpu_devices: dict[str, DeviceStat], gpu_util_snapshot: GPUSnapshot) -> GPUSnapshot:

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

        iter_max = max(util.curr_gpu_util, iter_prev_max)

        if (iter_max == util.curr_gpu_util):
            iter_curr_max = (device, util.curr_gpu_util)

        iter_prev_max = iter_curr_max[1]
    
    return gpu_util_snapshot

def PipelineWrapper(
    model: AutoModel, 
    tokenizer: AutoTokenizer, 
    chat: dict[str, any],
    gpu_state: GPU,
    gpu_devices: dict[str, DeviceStat],
    gpu_snapshot: GPUSnapshot
) -> tuple[str, GPUSnapshot]:

    gpu_util_snapshot = _gpu_check(gpu_devices, gpu_snapshot)

    tokens = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")

    with torch.inference_mode():

        outputs = model.generate(
            **tokens,
            cache_implementation = "offloaded" if gpu_state.offload_flag else None
        )

        return (tokenizer.decode(outputs[0][tokens["input_ids"].shape[-1]:]), gpu_util_snapshot)

def LoadModel(
    model_id: str, 
    gpu_state: GPU, 
    gpu_devices: dict[str, DeviceStat],
    gpu_snapshot: GPUSnapshot
) -> ModelLoad:

    if CatalogChecker(model_id) and gpu_state.auto_flag:
        print("Model is already in memory")
        return

    elif CatalogChecker(model_id) and gpu_state.auto_flag:
        
        runtime_weights = CatalogPull(mode="dict")
        
        for automodel, autotokenizer in runtime_weights.items():
            
            del automodel
            del autotokenizer
            
        torch.cuda.empty_cache()
        gc.collect()

   # Check current GPU VRAM before a load

    if not gpu_state.auto_flag:
      gpu_snapshot = _gpu_check(gpu_devices, gpu_snapshot)

    model: AutoModel = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto" if gpu_state.auto_flag else "cuda:0")
    tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_id)

    return ModelLoad(
        model=model,
        tokenizer=tokenizer,
        snapshot=gpu_snapshot
        )

def RoutePrompt(config: ModelConfig, payload: PromptPayload, gpu_snapshot: GPUSnapshot, gpu_state: GPU) -> tuple[str, GPUSnapshot]:

    loaded: tuple | None = LoadModel(config.model, gpu_state, GPU_DEVICES, gpu_snapshot)

    if loaded is None:

        model_runtime = CatalogPull(mode="dict")[config.model]

        return PipelineWrapper(
            model=model_runtime.automodel, 
            tokenizer=model_runtime.autotokenizer, 
            chat=payload.Inputs, 
            gpu_snapshot=gpu_snapshot,
            gpu_state=gpu_state,
            gpu_devices=GPU_DEVICES
        )

    return PipelineWrapper(
        model=loaded.model, 
        tokenizer=loaded.tokenizer, 
        chat=payload.Inputs, 
        gpu_snapshot=gpu_snapshot,
        gpu_state=gpu_state,
        gpu_devices=GPU_DEVICES
    )

def BroadcastEvaluate(config: ModelConfig, prompt: PromptPayload = None, gpu_snapshot: GPUSnapshot = None, tokens_length: int = None) -> BroadcastConfigReply:

    max_new_tokens = None
    input_tokens = None
    initial_gpu_snapshot = gpu_snapshot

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
                conversation=prompt.Inputs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False
            )

    except OSError:

        tokenizer = AutoTokenizer.from_pretrained(config.model)
        input_tokens = tokenizer.apply_chat_template(
            conversation=prompt.Inputs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False
        )

    window_ratio = config.context_window / (len(input_tokens or []) + (max_new_tokens or 0))
    print(f"Context window: {config.context_window}, Output budget: {max_new_tokens if max_new_tokens else input_tokens}, Context window ratio: {window_ratio}")
            
    if window_ratio < 0.50:
        return BroadcastConfigReply(reply="GOOD")
    elif window_ratio < 0.75 and window_ratio > 0.50:
        return BroadcastConfigReply(reply="RISKY")
    elif window_ratio > 0.75:
        return BroadcastConfigReply(reply="NOT GOOD")
