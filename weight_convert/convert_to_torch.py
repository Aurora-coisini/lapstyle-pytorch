"""Convert neutral Paddle arrays into PyTorch state dictionaries."""

import argparse
import json
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network import (  # noqa: E402
    DecoderNet,
    Encoder,
    LapStyleDiscriminator,
    RevisionNet,
    map_paddle_key,
    map_vgg_key,
)


def build_targets(kind):
    if kind == "vgg":
        encoder = Encoder()
        return {"state": encoder}
    return {
        "net_enc": Encoder(),
        "net_dec": DecoderNet(),
        "net_rev": RevisionNet(),
        "net_rev_2": RevisionNet(),
        "netD": LapStyleDiscriminator(),
    }


def convert_group(arrays, group, target_net, kind):
    converted = OrderedDict()
    source_keys = set()
    ignored_source_keys = []
    for flat_key, value in arrays.items():
        source_group, source_key = flat_key.split("::", 1)
        if source_group != group:
            continue
        source_keys.add(source_key)
        torch_key = (
            map_vgg_key(source_key)
            if kind == "vgg"
            else map_paddle_key(source_key)
        )
        if torch_key is None:
            ignored_source_keys.append(source_key)
            continue
        converted[torch_key] = torch.from_numpy(value.copy())

    target_state = target_net.state_dict()
    added_tracking = []
    for key, tensor in target_state.items():
        if key in converted:
            continue
        if key.endswith(".num_batches_tracked"):
            converted[key] = torch.zeros((), dtype=torch.int64)
            added_tracking.append(key)
            continue
        raise KeyError(f"Missing source tensor for target key: {key}")

    extra = sorted(set(converted) - set(target_state))
    if extra:
        raise KeyError(f"Unexpected converted keys: {extra}")
    for key, tensor in converted.items():
        if tuple(tensor.shape) != tuple(target_state[key].shape):
            raise ValueError(
                f"Shape mismatch for {key}: "
                f"source={tuple(tensor.shape)} "
                f"target={tuple(target_state[key].shape)}"
            )

    target_net.load_state_dict(converted, strict=True)
    return (
        converted,
        sorted(source_keys),
        added_tracking,
        sorted(ignored_source_keys),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrays", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--kind", choices=["model", "vgg"], required=True)
    args = parser.parse_args()

    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    target_nets = build_targets(args.kind)
    reports = {}
    converted_nets = OrderedDict()

    with np.load(args.arrays, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
        groups = (
            {"state": target_nets["state"]}
            if args.kind == "vgg"
            else target_nets
        )
        for group, target_net in groups.items():
            (
                converted,
                source_keys,
                added_tracking,
                ignored_source_keys,
            ) = convert_group(
                arrays, group, target_net, args.kind
            )
            converted_nets[group] = converted
            reports[group] = {
                "source_tensor_count": len(source_keys),
                "torch_tensor_count": len(converted),
                "added_num_batches_tracked": added_tracking,
                "ignored_source_tensors": ignored_source_keys,
                "strict_load_passed": True,
            }

    package = {
        "format": "lapstyle-pytorch-v1",
        "kind": args.kind,
        "source": metadata["source"],
        "source_sha256": metadata["source_sha256"],
        "converted_utc": datetime.now(timezone.utc).isoformat(),
        "pytorch_version": torch.__version__,
    }
    if args.kind == "vgg":
        package["state_dict"] = converted_nets["state"]
    else:
        package["nets"] = converted_nets

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(package, output)

    report = {
        "source_npz": str(Path(args.arrays).resolve()),
        "metadata": str(Path(args.metadata).resolve()),
        "output": str(output.resolve()),
        "output_bytes": output.stat().st_size,
        "pytorch_version": torch.__version__,
        "networks": reports,
        "passed": True,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"Converted {len(arrays)} arrays to {output}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
