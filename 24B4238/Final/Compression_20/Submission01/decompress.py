#!/usr/bin/env python3
"""Entry point: reconstruct the dense bf16 checkpoint (near-lossless 40% tier).

    python decompress.py \\
        --model_name <model_name> \\
        --checkpoint_path <checkpoint_path> \\
        --output_path <output_path>

Runs offline: the model architecture is rebuilt from config.json shipped
inside --checkpoint_path, never fetched by --model_name over the network.
"""

from __future__ import annotations

import argparse

from decompression import decompress_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decompress a Qwen3.5-4B checkpoint.")
    parser.add_argument("--model_name", default="Qwen-3.5-4B", help="Base model name (placeholder; never used to locate the model).")
    parser.add_argument("--checkpoint_path", required=True, help="Path to the compressed checkpoint.")
    parser.add_argument("--output_path", required=True, help="Where to write the decompressed checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decompress_checkpoint(args.model_name, args.checkpoint_path, args.output_path)


if __name__ == "__main__":
    main()
