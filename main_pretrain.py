"""Pretrain CORE with two augmented views. Launch with python or torchrun."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from core.model import CORE, build_encoder, cross_view_loss
from data.images import DATASETS, load_splits
from core.lars import LARS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50", "vit_small"])
    parser.add_argument("--patch-size", type=int, help="Required for ViT-Small")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Global batch across all ranks")
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--output-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--download", action="store_true", help="Download torchvision CIFAR splits")
    args = parser.parse_args(argv)
    defaults = {"cifar10": 1000, "cifar100": 1000, "imagenet100": 400, "imagenet": 100}
    if args.epochs is None:
        args.epochs = defaults[args.dataset]
    if args.backbone is None:
        args.backbone = "resnet50" if args.dataset == "imagenet" else "resnet18"
    if args.batch_size is None:
        args.batch_size = 1024 if args.dataset == "imagenet" else 256
    if args.epochs < 1 or args.warmup_epochs < 0 or args.temperature <= 0:
        parser.error("Use positive epochs and temperature, and nonnegative warmup epochs.")
    return args


@torch.no_grad()
def online_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        logits = model.online_probe(model.backbone(images.to(device)))
        correct += (logits.argmax(dim=1) == labels.to(device)).sum().item()
        total += len(labels)
    return 100 * correct / total


def per_rank_batch_size(global_batch_size, world_size):
    if global_batch_size % world_size or global_batch_size // world_size < 2:
        raise ValueError("The global batch must divide evenly across ranks with at least two images per rank.")
    return global_batch_size // world_size


def build_optimizers(core, global_batch_size):
    scale = global_batch_size / 256
    encoder_optimizer = LARS([*core.backbone.parameters(), *core.projector.parameters()],
                             lr=0.3 * scale, momentum=0.9, weight_decay=1e-6,
                             eta=0.02, clip_lr=True, exclude_bias_n_norm=True)
    probe_optimizer = torch.optim.SGD(core.online_probe.parameters(), lr=0.1 * scale, momentum=0.9)
    return encoder_optimizer, probe_optimizer


def train(args, rank, world, device):
    local_batch = per_rank_batch_size(args.batch_size, world)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed)
    if rank == 0:
        training, validation = load_splits(args.dataset, args.data, pretrain=True, download=args.download)
    if world > 1:
        dist.barrier()
    if rank != 0:
        training, validation = load_splits(args.dataset, args.data, pretrain=True)
    sampler = DistributedSampler(training, seed=args.seed, drop_last=True) if world > 1 else None
    train_loader = DataLoader(training, batch_size=local_batch, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(validation, batch_size=local_batch, num_workers=args.workers)
    steps = len(train_loader)
    if not steps:
        raise ValueError("The training split must contain at least one full global batch.")
    num_classes, size, _, _ = DATASETS[args.dataset]
    spec = dict(name=args.backbone, image_size=size, patch_size=args.patch_size)
    encoder, width = build_encoder(**spec)
    core = CORE(encoder, width, num_classes, args.hidden_dim, args.output_dim).to(device)
    model = core
    if world > 1:
        if device.type == "cuda":
            core = torch.nn.SyncBatchNorm.convert_sync_batchnorm(core)
        model = DistributedDataParallel(core, device_ids=[device.index] if device.type == "cuda" else None)
    torch.manual_seed(args.seed + rank)
    encoder_optimizer, probe_optimizer = build_optimizers(core, args.batch_size)
    encoder_group = encoder_optimizer.param_groups[0]
    base_lr = encoder_group["lr"]
    total_steps = args.epochs * steps
    warmup = min(args.warmup_epochs * steps, total_steps)
    config = {**vars(args), "data": str(args.data.resolve()), "output": str(args.output.resolve()),
              "world_size": world, "device_type": device.type, "torch": str(torch.__version__),
              "torchvision": str(torchvision.__version__), "train_count": len(training),
              "validation_count": len(validation), "global_base_lr": base_lr,
              "batch_size_per_rank": local_batch, "encoder_optimizer": type(encoder_optimizer).__name__,
              "encoder_weight_decay": encoder_group["weight_decay"],
              "online_probe_optimizer": type(probe_optimizer).__name__}
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for epoch in range(args.epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_loss = torch.zeros((), device=device)
        if world > 1:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()
        for batch_idx, ((x1, x2), labels) in enumerate(train_loader):
            step = epoch * steps + batch_idx
            if step < warmup:
                factor = (step + 1) / warmup
            else:
                progress = (step - warmup) / max(total_steps - warmup - 1, 1)
                factor = (1 + math.cos(math.pi * progress)) / 2
            encoder_group["lr"] = base_lr * factor
            encoder_optimizer.zero_grad(set_to_none=True)
            probe_optimizer.zero_grad(set_to_none=True)
            z1, z2, logits1, logits2 = model(x1.to(device), x2.to(device))
            nce = cross_view_loss(z1, z2, args.temperature)
            labels = labels.to(device)
            probe_loss = (F.cross_entropy(logits1, labels) + F.cross_entropy(logits2, labels)) / 2
            torch.autograd.backward((nce, probe_loss))
            encoder_optimizer.step()
            probe_optimizer.step()
            epoch_loss += nce.detach()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - epoch_start
        peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        if world > 1:
            maxima = torch.tensor([elapsed, peak_bytes], device=device, dtype=torch.float64)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            elapsed, peak_bytes = maxima.tolist()
            dist.all_reduce(epoch_loss)
        if rank == 0:
            accuracy = online_accuracy(core, val_loader, device)
            record = {"epoch": epoch + 1, "contrastive_loss": epoch_loss.item() / (world * steps),
                      "online_top1_pct": accuracy, "train_seconds": elapsed,
                      "train_images_per_second": steps * args.batch_size / elapsed,
                      "peak_cuda_allocated_mib": peak_bytes / 2**20 if device.type == "cuda" else None}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            tmp = args.output / "last.pt.tmp"
            torch.save({"encoder_spec": spec, "backbone": core.backbone.state_dict(),
                        "projector": core.projector.state_dict(), "online_probe": core.online_probe.state_dict(),
                        "dataset": args.dataset, "epoch": epoch + 1}, tmp)
            tmp.replace(args.output / "last.pt")
        if world > 1:
            dist.barrier()


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo")
    try:
        train(args, dist.get_rank() if world > 1 else 0, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
