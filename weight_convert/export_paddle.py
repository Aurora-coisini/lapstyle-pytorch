"""Export a Paddle checkpoint to a framework-neutral NPZ archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import paddle


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_numpy(value):
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def tensor_description(value):
    array = as_numpy(value)
    return {
        "shape": [int(value) for value in array.shape],
        "dtype": str(array.dtype),
    }


def flatten_state(state, kind):
    arrays = {}
    descriptions = {}
    if kind == "model":
        for group, values in state.items():
            if not isinstance(values, dict):
                raise TypeError(f"Expected nested net state for {group}")
            for key, value in values.items():
                flat_key = f"{group}::{key}"
                arrays[flat_key] = as_numpy(value)
                descriptions[flat_key] = tensor_description(value)
    else:
        for key, value in state.items():
            flat_key = f"state::{key}"
            arrays[flat_key] = as_numpy(value)
            descriptions[flat_key] = tensor_description(value)
    return arrays, descriptions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--kind", choices=["model", "vgg"], required=True)
    args = parser.parse_args()

    source = Path(args.weights).resolve()
    state = paddle.load(str(source))
    arrays, descriptions = flatten_state(state, args.kind)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output), **arrays)

    metadata = {
        "source": str(source),
        "source_sha256": file_sha256(source),
        "source_bytes": source.stat().st_size,
        "kind": args.kind,
        "paddle_version": paddle.__version__,
        "tensor_count": len(arrays),
        "tensors": descriptions,
    }
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"Exported {len(arrays)} tensors to {output}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
