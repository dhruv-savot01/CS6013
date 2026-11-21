#!/usr/bin/env python3
"""Entry point: compress a local Qwen3.5-4B checkpoint (near-lossless 40% tier).

    python compress.py \\
        --model_name <model_name> \\
        --checkpoint_path <checkpoint_path> \\
        --output_path <output_path>
"""

from __future__ import annotations

import argparse

from compression import compress_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compress a Qwen3.5-4B checkpoint.")
    parser.add_argument("--model_name", default="Qwen-3.5-4B", help="Base model name (placeholder; never used to locate the model).")
    parser.add_argument("--checkpoint_path", required=True, help="Path to the base model checkpoint.")
    parser.add_argument("--output_path", required=True, help="Where to write the compressed checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compress_checkpoint(args.model_name, args.checkpoint_path, args.output_path)


if __name__ == "__main__":
    main()
