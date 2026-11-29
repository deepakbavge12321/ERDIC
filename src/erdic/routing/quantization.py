from typing import Any


def nf4_configuration(device: str, saved: dict[str, Any] | None = None):
    import torch
    from transformers import BitsAndBytesConfig

    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if saved is not None:
        if not saved.get("load_in_4bit") or saved.get("bnb_4bit_quant_type") != "nf4":
            raise ValueError("router quantization config must describe a 4-bit NF4 base")
        return BitsAndBytesConfig.from_dict({**saved, "bnb_4bit_compute_dtype": str(dtype).removeprefix("torch.")})
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
    )
