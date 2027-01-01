from typing import Literal
from types import NoneType

from dataclasses import dataclass
from collections.abc import Callable

import datetime

from gateway_process import (

    BroadcastConfigReply,
    GPUSnapshot,
    GPU,

    RoutePrompt,
    LoadModel,
    BroadcastEvaluate,
)

from catalog_manager import (
    ModelConfig,
    CatalogPull
)

STORE_PATH = "/storage/store.json"

@dataclass(slots=True)
class PromptPayload:
    Inputs:                 dict[str, any]
    Metadata:               dict[str, any]
    Model:                  str 

# ------------------------------------------------------------

def Broadcast(
    prompt: PromptPayload, 
    gpu_snapshot: GPUSnapshot, 
    tokens_length: int = None, 
    for_fallback: bool = False
) -> dict[str, BroadcastConfigReply] | Literal[False]:

    """
        Function to pass in broadcast can be anything as long as 
        it works with the passed token length and evaluates against
        it. Broadcast is model-agnostic, so no model name is passed
        here. Callable could return Broadcast___Reply depending on
        the func's purpose.

    """

    in_mem_catalog: list[ModelConfig] | None = CatalogPull(mode="list") if not for_fallback else None
    in_mem_fallback_catalog: list[ModelConfig] | None = CatalogPull(mode="list", fallback=True) if for_fallback else None

    if not in_mem_catalog and not for_fallback:
        print("No model configurations are listed yet, please register a model configuration first.")
        return False

    if not in_mem_fallback_catalog and for_fallback:
        print("No fallback model configurations are listed yet, please register a fallback model configuration first.")
        return False

    if tokens_length is None:

        if for_fallback:

            eval_response = {
                config.model: BroadcastEvaluate(
                    config=config,
                    prompt=prompt,
                    gpu_snapshot=gpu_snapshot
                    )
                    for config in in_mem_catalog
                }

            return eval_response

        eval_response = {
            config.model: BroadcastEvaluate(
                config=config,
                prompt=prompt,
                gpu_snapshot=gpu_snapshot
                )
                for config in in_mem_catalog
            }
        
        return eval_response

    elif (tokens_length is not None):

        if for_fallback:

            eval_response = {
                config.model: BroadcastEvaluate(
                    config=config,
                    tokens_length=tokens_length
                    )
                    for config in in_mem_fallback_catalog
                }

            return eval_response

        eval_response = {
            config.model: BroadcastEvaluate(
                config=config,
                tokens_length=tokens_length
                )
                for config in in_mem_catalog
            }
        
        return eval_response
    
async def Route(
    gpu_snapshot: GPUSnapshot,
    model: str | list[str] = None, 
    payload: PromptPayload | list[PromptPayload] = None, 
    multi: bool = False,
    gpu: GPU = None,
) -> tuple[str, GPUSnapshot] | dict[str | Literal["error"], any] | Callable:

    in_mem_catalog: dict[str, ModelConfig] = CatalogPull(mode="dict")

    if isinstance(model, NoneType):
        broadcast_response: dict[str, BroadcastConfigReply] = Broadcast(
            payload, 
            gpu_snapshot
        )

        for model, config in broadcast_response.items():

            if config.reply == "NOT GOOD":
              broadcast_response = Fallback(payload)

            elif config.reply == "GOOD":
                return LoadModel

        return broadcast_response

    elif (multi):
        
        if (isinstance(model, list) and isinstance(payload, list)):
            multi_results: dict[str, str | list[str]] = {}

            for i in range(len(model)):

                if model[i] not in multi_results:
                    
                    multi_results[model[i]] = [RoutePrompt(
                        config=in_mem_catalog[model[i]],
                        payload=payload[i],
                        gpu_snapshot=gpu_snapshot,
                        gpu_state=gpu
                    )]

                elif model[i] in multi_results:

                    multi_results[model[i]].append(
                        RoutePrompt(
                            config=in_mem_catalog[model[i]],
                            payload=payload[i],
                            gpu_snapshot=gpu_snapshot,
                            gpu_state=gpu
                        )
                    )   

            return multi_results

    return RoutePrompt

async def Router(model: str | None, payload: dict[str, any], gpu: GPU) -> dict[str | Literal["error"], any]:

    if (len(payload.items()) == 0):
        print("Empty payload object.")
        return {"error": "Empty payload object."}

    wrapped_payload = PromptPayload(
        Inputs=payload,
        Metadata={'Datetime': datetime.datetime},
        Model=model
    )

    RoutedRequest: dict[str, any] | Callable = None

    RoutedRequest: dict[str, any] | Callable = await Route(
        gpu.gpu_snapshot,
        model or None, 
        wrapped_payload,
        gpu=gpu
    )

    if isinstance(RoutedRequest, Callable):
        return  RoutedRequest(config=CatalogPull(mode="dict")[model], payload=wrapped_payload, gpu_snapshot=gpu.gpu_snapshot, gpu_state=gpu)
    else:
        return RoutedRequest
