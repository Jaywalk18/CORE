import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare_cifar(name, root):
    from torchvision.datasets import CIFAR10, CIFAR100

    dataset = {"cifar10": CIFAR10, "cifar100": CIFAR100}[name]
    for split, training in (("train", True), ("test", False)):
        samples = dataset(root=root, train=training, download=True)
        print(f"{split}: {len(samples)} images, {len(samples.classes)} classes")


def prepare_imagenet(source, target):
    from torchvision.datasets.imagenet import parse_devkit_archive, parse_train_archive, parse_val_archive

    archives = ("ILSVRC2012_devkit_t12.tar.gz", "ILSVRC2012_img_train.tar", "ILSVRC2012_img_val.tar")
    devkit, train, val = (source / name for name in archives)
    for path in (devkit, train, val):
        if not path.is_file():
            raise FileNotFoundError(path)
    parse_devkit_archive(target, file=str(devkit))
    parse_train_archive(target, file=str(train))
    parse_val_archive(target, file=str(val))


def prepare_subset(source, target, copy):
    # Class IDs from solo-learn's ImageNet-100 subset script.
    # https://github.com/vturrisi/solo-learn/blob/9187ea39c2c3f43c455ab06664d2b019a9802954/scripts/utils/make_imagenet100.py
    classes = Path(__file__).with_name("imagenet100.txt").read_text(encoding="ascii").splitlines()
    if len(classes) != 100 or len(set(classes)) != 100:
        raise ValueError("Expected 100 distinct ImageNet class IDs.")
    class_dirs = {}
    for split in ("train", "val"):
        class_dirs[split] = [(source / split / wnid).resolve(strict=True) for wnid in classes]
        if len(set(class_dirs[split])) != len(classes):
            raise ValueError(f"{split} contains class directories pointing to the same location.")
        for path in class_dirs[split]:
            if not any(f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in path.iterdir()):
                raise ValueError(f"No images in {path}")
    if set(class_dirs["train"]).intersection(class_dirs["val"]):
        raise ValueError("Training and validation class directories overlap.")
    for split, paths in class_dirs.items():
        (target / split).mkdir()
        for wnid, path in zip(classes, paths):
            dest = target / split / wnid
            if copy:
                shutil.copytree(path, dest)
            else:
                dest.symlink_to(path, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare the datasets used in CORE.")
    commands = parser.add_subparsers(dest="dataset", required=True)
    for name in ("cifar10", "cifar100"):
        commands.add_parser(name).add_argument("root", type=Path, help="Torchvision dataset root")
    for name in ("imagenet", "imagenet100"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path, help="ILSVRC archives or prepared ImageNet root")
        command.add_argument("output", type=Path, help="New dataset directory")
        if name == "imagenet100":
            command.add_argument("--copy", action="store_true", help="Copy images instead of linking folders")
    args = parser.parse_args()
    if args.dataset.startswith("cifar"):
        prepare_cifar(args.dataset, args.root)
        return
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() or args.output.is_symlink():
        parser.error(f"Choose a new output directory: {args.output}")
    if args.dataset == "imagenet100" and any(output.is_relative_to(source / split) for split in ("train", "val")):
        parser.error("Choose an output outside the source train and val directories.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "dataset"
        target.mkdir()
        if args.dataset == "imagenet":
            prepare_imagenet(source, target)
        else:
            prepare_subset(source, target, args.copy)
        target.rename(output)
    print(output)


if __name__ == "__main__":
    main()
