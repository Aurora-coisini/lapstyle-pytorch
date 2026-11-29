"""Minimal PyTorch trainer for the three LapStyle stages."""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import DraftModel, RevisionModel  # noqa: E402
from train.dataset import LapStyleDataset  # noqa: E402
from train.scheduler import make_nonlinear_scheduler  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["draft", "revision1", "revision2"])
    parser.add_argument("--load")
    parser.add_argument("--resume")
    parser.add_argument("--output-dir")
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--snapshot-interval", type=int)
    parser.add_argument("--log-interval", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_model(config, stage, device):
    vgg_path = resolve_path(config["vgg_weights"])
    vgg_package = torch.load(
        vgg_path, map_location="cpu", weights_only=False
    )
    if vgg_package.get("kind") != "vgg":
        raise ValueError(f"Expected converted VGG package: {vgg_path}")
    vgg_state = vgg_package["state_dict"]
    if stage == "draft":
        model = DraftModel(
            vgg_state,
            content_weight=float(config["model"]["content_weight"]),
            style_weight=float(config["model"]["style_weight"]),
        )
    else:
        stage_number = 1 if stage == "revision1" else 2
        model = RevisionModel(
            stage_number,
            vgg_state,
            content_weight=float(config["model"]["content_weight"]),
            style_weight=float(config["model"]["style_weight"]),
        )
    for name, net in model.nets.items():
        model.nets[name] = net.to(device)
    return model


def build_optimizers(model, config, stage):
    lr = float(config["lr_scheduler"]["learning_rate"])
    decay = float(config["lr_scheduler"]["lr_decay"])
    generator_parameters = (
        model.net_dec.parameters()
        if stage == "draft"
        else model.generator.parameters()
    )
    optimizer_g = torch.optim.Adam(
        generator_parameters,
        lr=lr,
        betas=(
            float(config["optimizer"]["optimG"].get("beta1", 0.9)),
            float(config["optimizer"]["optimG"].get("beta2", 0.999)),
        ),
    )
    optimizer_d = None
    if stage != "draft":
        optimizer_d = torch.optim.Adam(
            model.netD.parameters(),
            lr=lr,
            betas=(
                float(config["optimizer"]["optimD"].get("beta1", 0.9)),
                float(config["optimizer"]["optimD"].get("beta2", 0.999)),
            ),
        )
    scheduler_g = make_nonlinear_scheduler(optimizer_g, decay)
    scheduler_d = (
        make_nonlinear_scheduler(optimizer_d, decay)
        if optimizer_d is not None
        else None
    )
    return optimizer_g, optimizer_d, scheduler_g, scheduler_d


def save_weight(model, output_dir, iteration):
    path = output_dir / f"iter_{iteration}_weight.pt"
    model.save_weight(str(path))
    return path


def save_checkpoint(
    model,
    optimizer_g,
    optimizer_d,
    scheduler_g,
    scheduler_d,
    output_dir,
    iteration,
):
    checkpoint = {
        "format": "lapstyle-pytorch-train-checkpoint-v1",
        "iteration": iteration,
        "nets": {
            name: net.state_dict() for name, net in model.nets.items()
        },
        "optimG": optimizer_g.state_dict(),
        "schedulerG": scheduler_g.state_dict(),
    }
    if optimizer_d is not None:
        checkpoint["optimD"] = optimizer_d.state_dict()
        checkpoint["schedulerD"] = scheduler_d.state_dict()
    path = output_dir / f"iter_{iteration}_checkpoint.pt"
    torch.save(checkpoint, path)
    return path


def resume_checkpoint(
    path,
    model,
    optimizer_g,
    optimizer_d,
    scheduler_g,
    scheduler_d,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for name, net in model.nets.items():
        if name in checkpoint["nets"]:
            net.load_state_dict(checkpoint["nets"][name], strict=True)
    optimizer_g.load_state_dict(checkpoint["optimG"])
    scheduler_g.load_state_dict(checkpoint["schedulerG"])
    if optimizer_d is not None and "optimD" in checkpoint:
        optimizer_d.load_state_dict(checkpoint["optimD"])
        scheduler_d.load_state_dict(checkpoint["schedulerD"])
    return int(checkpoint["iteration"])


def main():
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    configure_runtime()
    set_seed(args.seed)
    device = torch.device(args.device)
    config = load_config(args.config)
    args.stage = args.stage or config["stage"]

    run_cfg = config["run"]
    output_dir = Path(args.output_dir or resolve_path(run_cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    total_iters = args.max_iters or int(run_cfg["total_iters"])
    batch_size = args.batch_size or int(run_cfg["batch_size"])
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(run_cfg.get("num_workers", 0))
    )
    snapshot_interval = (
        args.snapshot_interval
        or int(run_cfg.get("snapshot_interval", 5000))
    )
    log_interval = args.log_interval or int(run_cfg.get("log_interval", 10))

    model = build_model(config, args.stage, device)
    if args.load:
        loaded = model.load_weights(args.load)
        print(f"Loaded pretrained networks: {', '.join(loaded)}")
    optimizer_g, optimizer_d, scheduler_g, scheduler_d = build_optimizers(
        model, config, args.stage
    )
    start_iter = 0
    if args.resume:
        start_iter = resume_checkpoint(
            args.resume,
            model,
            optimizer_g,
            optimizer_d,
            scheduler_g,
            scheduler_d,
        )
        print(f"Resumed at iteration {start_iter}")

    dataset_cfg = config["dataset"]
    dataset = LapStyleDataset(
        content_root=resolve_path(dataset_cfg["content_root"]),
        style_root=resolve_path(dataset_cfg["style_root"]),
        load_size=int(dataset_cfg["load_size"]),
        crop_size=int(dataset_cfg["crop_size"]),
    )
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "drop_last": True,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    dataloader = torch.utils.data.DataLoader(dataset, **loader_kwargs)

    print(
        f"stage={args.stage} images={len(dataset)} batch_size={batch_size} "
        f"iterations={total_iters} device={device} output={output_dir}"
    )
    iterator = iter(dataloader)
    started = time.time()
    iteration = start_iter
    while iteration < total_iters:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        content = batch["ci"].to(device, non_blocking=True)
        style = batch["si"].to(device, non_blocking=True)
        if args.stage == "draft":
            losses = model.train_step(content, style, optimizer_g)
        else:
            losses = model.train_step(
                content, style, optimizer_g, optimizer_d
            )
        scheduler_g.step()
        if scheduler_d is not None:
            scheduler_d.step()
        iteration += 1

        if iteration % log_interval == 0 or iteration == 1:
            fields = " ".join(
                f"{name}: {value.detach().item():.4f}"
                for name, value in losses.items()
            )
            print(
                f"Iter: {iteration}/{total_iters} "
                f"lr: {scheduler_g.get_last_lr()[0]:.3e} {fields}",
                flush=True,
            )
        if iteration % snapshot_interval == 0 or iteration == total_iters:
            weight_path = save_weight(model, output_dir, iteration)
            checkpoint_path = save_checkpoint(
                model,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                output_dir,
                iteration,
            )
            print(f"Saved {weight_path}")
            print(f"Saved {checkpoint_path}", flush=True)

    elapsed = time.time() - started
    print(f"Training finished in {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()
