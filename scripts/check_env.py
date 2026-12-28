"""Environment and SciBERT tokenizer readiness check (D1 gate)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    failures: list[str] = []

    print(f"Python: {sys.version}")
    if sys.version_info < (3, 11):
        failures.append(f"Python >= 3.11 required, got {sys.version_info}")

    # Cache dirs on E:\
    hf_home = os.environ.get("HF_HOME", "")
    torch_home = os.environ.get("TORCH_HOME", "")
    print(f"HF_HOME={hf_home}")
    print(f"TORCH_HOME={torch_home}")
    if not hf_home.upper().startswith("E:\\") and not hf_home.upper().startswith("E:/"):
        failures.append(f"HF_HOME should be on E:\\, got '{hf_home}'")
    if not torch_home.upper().startswith("E:\\") and not torch_home.upper().startswith("E:/"):
        failures.append(f"TORCH_HOME should be on E:\\, got '{torch_home}'")

    # Core imports + numpy 2 guard
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import scipy
    import sklearn
    import streamlit as st
    import torch
    import transformers
    import yaml

    print(
        f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}, "
        f"pandas={pd.__version__}, pyarrow={pa.__version__}, "
        f"transformers={transformers.__version__}, streamlit={st.__version__}, yaml={yaml.__version__}"
    )
    if int(np.__version__.split(".")[0]) != 2:
        failures.append(f"Expected numpy 2.x, got {np.__version__}")

    try:
        import gensim

        print(f"gensim={gensim.__version__} (Plan A active)")
    except ImportError:
        print("gensim=NOT INSTALLED (Plan B PyTorch Skip-gram / random embed fallback)")

    # CUDA & bf16 check
    cuda_ok = torch.cuda.is_available()
    print(f"torch={torch.__version__}, cuda_available={cuda_ok}")
    if not cuda_ok:
        failures.append("CUDA is not available")
    else:
        dev_name = torch.cuda.get_device_name(0)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"GPU[0]={dev_name}, bf16_supported={bf16_ok}")
        if not bf16_ok:
            failures.append("GPU does not support bf16")
        try:
            x = torch.randn(4, 16, device="cuda")
            lin = torch.nn.Linear(16, 8).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = lin(x)
            assert y.shape == (4, 8)
            print("bf16 autocast forward: OK")
        except Exception as exc:
            failures.append(f"bf16 autocast forward failed: {exc}")

    # D1 mandatory SciBERT Fast Tokenizer check
    model_id = "allenai/scibert_scivocab_uncased"
    print(f"Loading Fast Tokenizer: {model_id} ...")
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if not getattr(tok, "is_fast", False):
            failures.append("SciBERT tokenizer is not a fast tokenizer")
        sample = tok(
            "We prove Sobolev bounds for $\\Delta u = f$.",
            return_offsets_mapping=True,
            truncation=True,
            max_length=64,
        )
        print(
            f"SciBERT tokenizer OK: vocab_size={len(tok)}, is_fast={tok.is_fast}, "
            f"sample_tokens={len(sample['input_ids'])}"
        )
    except Exception as exc:
        failures.append(f"Failed to load SciBERT tokenizer ({model_id}): {exc}")

    # Local editable package check
    try:
        import mal

        print(f"mal package OK: {Path(mal.__file__).resolve()}")
    except Exception as exc:
        failures.append(f"Failed to import mal package: {exc}")

    if failures:
        print("\n[CHECK_ENV FAILED]")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\n[CHECK_ENV PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
