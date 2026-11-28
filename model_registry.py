"""Pinned official model revisions, shared by local runs and the Colab notebook."""
MODELS = {
    'generator': {'repo':'Qwen/Qwen3-0.6B','revision':'c1899de289a04d12100db370d81485cdf75e47ca','folder':'qwen3-0.6b','weights':'model.safetensors'},
    'xlmr': {'repo':'FacebookAI/xlm-roberta-base','revision':'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089','folder':'xlm-roberta-base','weights':'model.safetensors'},
    'repair': {'repo':'google/mt5-small','revision':'73fb5dbe4756edadc8fbe8c769b0a109493acf7a','folder':'mt5-small','weights':'pytorch_model.bin'},
}
