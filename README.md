<img src="./logo.png"/>

# HuggingFace-Gateway-L

A self-service, lightweight GPU-informed gateway for HuggingFace-based LLMs. Register each model's config, context window in a runtime catalog persisted to JSON.

> Work in progress.

---

## How it works

1. **Register** a model is registered entering its HF configuration: model-id, context_window (if possible), and last_update (defaults to current datetime)
2. **Store** a model configuration is stored in the local config store (`store.py` with a JSON mirror in `store.json` for persistency).
3. **Route a prompt**: Simply pass a chat-templated message to Router() and the router looks up the stored config for the requested model, checks the GPU memory footprint, and loads the model and tokenizer that's offloaded if GPU util is high. If the GPU util mean across devices peaks, the device map automatically sets to ```"auto"```
5. **Broadcast** when no model is given or the context window is too large: it broadcasts and counts the prompt's actual input tokens (via the tokenizer chat template, plus the model's GenerationConfig output budget where available) against every stored model's context window, and each model is flagged GOOD, RISKY, or NOT GOOD based on the window ratio (<50%, <75%, ≥75%). 

## Config store

Each model entry holds the values the router needs to serve it plus the endpoint and key. Changes made at runtime are written to the Python store for in-memory performance and stored to JSON permanently.

# Sample Model API Configures

### Model Catalog - Python Runtime Memory
```python
model_config_catalog_dict: dict[str, ModelConfig] = {
    "Qwen/Qwen3-0.6B": ModelConfig(
        model="Qwen/Qwen3-0.6B",
        context_window=32_768,
        last_update="1798761600",
    ),
}
```

### Model Catalog - JSON Permanent Storage
```json
{
  "Qwen/Qwen3-0.6B": {
    "model": "Qwen/Qwen3-0.6B",
    "context_window": 32768,
    "last_update": "1798761600"
  },
  "meta-llama/Llama-3.2-1B": {
    "model": "meta-llama/Llama-3.2-1B",
    "context_window": 131072,
    "last_update": "1798761600"
  }
}
```

# Sample Model API Configuration

### Model Register

```bash
python catalog_manager.py \
    --manage register \
    --process single \
    --model "Qwen/Qwen3-0.6B" \
    --window 32768
```

### Model Update

```bash
python catalog_manager.py \
    --manage update \
    --process single \
    --model "Qwen/Qwen3-0.6B" \
    --window 65536
```

# Sample Fallback Catalog

```python
fallback_model_config_catalog_dict: dict[str, ModelConfig] = {
    name: ModelConfig(model=name, context_window=window, last_update="1798761600")
    for name, window in [
        ("meta-llama/Llama-3.1-8B", 131_072),
        ("google/gemma-2-9b", 8_192),
        ("Qwen/Qwen3-14B", 65_536),
        ("microsoft/phi-4", 16_384),
        ("HuggingFaceTB/SmolLM2-1.7B", 8_192),
    ]
}
```
