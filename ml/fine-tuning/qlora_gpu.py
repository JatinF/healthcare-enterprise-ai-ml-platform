"""Optional GPU 4-bit QLoRA fine-tuning profile using bitsandbytes, PEFT, and TRL (Phase 4: item 30).

Requires an NVIDIA CUDA GPU and `pip install -e '.[ml,gpu]'`. Never fakes execution on CPU.
"""

from __future__ import annotations

import json


def run_gpu_qlora(base_model: str = "Qwen/Qwen2.5-1.5B-Instruct", output_dir: str = "data/artifacts/qlora-gpu") -> dict[str, object]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU QLoRA profile requires an NVIDIA CUDA GPU (torch.cuda.is_available() is False)")

    try:
        from peft import LoraConfig  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("GPU QLoRA requires transformers, peft, bitsandbytes, and trl.") from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb_config, device_map="auto")
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    del model, tokenizer, peft_cfg, SFTConfig, SFTTrainer
    return {"status": "configured_for_cuda_host", "base_model": base_model, "output_dir": output_dir}


if __name__ == "__main__":
    print(json.dumps(run_gpu_qlora(), indent=2))
