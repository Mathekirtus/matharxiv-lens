"""MathArXiv-Lens (mal) package."""

import os

# Windows compatibility default for HuggingFace tokenizers
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
