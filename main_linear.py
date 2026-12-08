"""Fit and evaluate a fresh linear classifier on a frozen CORE backbone."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from core.model import build_encoder
from data.images import DATASETS, load_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New evaluation directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0, help="Linear classifier LR at batch size 256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Use positive epochs, batch size and learning rate.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        checkpoint_hash = digest.hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    spec = checkpoint["encoder_spec"]
    encoder, width = build_encoder(**spec)
    encoder.load_state_dict(checkpoint["backbone"], strict=True)
    encoder = encoder.to(device).requires_grad_(False).eval()
    classifier = torch.nn.Linear(width, DATASETS[args.dataset][0]).to(device)
    training, validation = load_splits(args.dataset, args.data, pretrain=False, download=args.download,
                                       image_size=spec["image_size"])
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=args.lr * args.batch_size / 256, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80], gamma=0.1)
    args.output.mkdir(parents=True, exist_ok=False)
    for _ in range(args.epochs):
        for images, labels in train_loader:
            with torch.no_grad():
                features = encoder(images.to(device))
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(classifier(features), labels.to(device)).backward()
            optimizer.step()
        scheduler.step()
    classifier.eval()
    correct1 = correct5 = total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            logits = classifier(encoder(images.to(device)))
            hits = logits.topk(5, dim=1).indices.eq(labels.to(device)[:, None])
            correct1 += hits[:, 0].sum().item()
            correct5 += hits.any(dim=1).sum().item()
            total += len(labels)

    result = {"dataset": args.dataset, "data": str(args.data.resolve()), "encoder_spec": spec,
              "pretrain_epoch": checkpoint["epoch"], "checkpoint_sha256": checkpoint_hash,
              "epochs": args.epochs, "batch_size": args.batch_size, "base_lr": args.lr, "seed": args.seed,
              "evaluation": "frozen backbone, final linear probe", "train_count": len(training),
              "validation_count": total, "top1_pct": 100 * correct1 / total, "top5_pct": 100 * correct5 / total}
    torch.save(classifier.state_dict(), args.output / "linear_head.pt")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
