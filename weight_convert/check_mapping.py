"""Verify converted numerical tensors against the neutral NPZ source."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network import map_paddle_key, map_vgg_key  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrays", required=True)
    parser.add_argument("--converted", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--kind", choices=["model", "vgg"], required=True)
    args = parser.parse_args()

    package = torch.load(args.converted, map_location="cpu", weights_only=False)
    checked = 0
    ignored = []
    groups = {}
    with np.load(args.arrays, allow_pickle=False) as archive:
        for flat_key in archive.files:
            group, source_key = flat_key.split("::", 1)
            torch_key = (
                map_vgg_key(source_key)
                if args.kind == "vgg"
                else map_paddle_key(source_key)
            )
            if torch_key is None:
                ignored.append(source_key)
                continue
            target_state = (
                package["state_dict"]
                if args.kind == "vgg"
                else package["nets"][group]
            )
            actual = target_state[torch_key]
            expected = torch.from_numpy(archive[flat_key])
            if actual.dtype != expected.dtype:
                raise TypeError(
                    f"Dtype mismatch for {flat_key}: "
                    f"{expected.dtype} != {actual.dtype}"
                )
            if tuple(actual.shape) != tuple(expected.shape):
                raise ValueError(
                    f"Shape mismatch for {flat_key}: "
                    f"{tuple(expected.shape)} != {tuple(actual.shape)}"
                )
            if not torch.equal(actual, expected):
                difference = (actual.float() - expected.float()).abs().max()
                raise ValueError(
                    f"Value mismatch for {flat_key}: max={difference.item()}"
                )
            checked += 1
            groups.setdefault(group, 0)
            groups[group] += 1

    report = {
        "checked_tensor_count": checked,
        "per_group": groups,
        "ignored_source_tensors": sorted(ignored),
        "exact_tensor_equality": True,
        "passed": True,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"Checked {checked} tensors: exact equality PASS")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
