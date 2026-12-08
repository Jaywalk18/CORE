from pathlib import Path

from torchvision import datasets, transforms as T

# Number of classes, default image size, channel means and standard deviations.
DATASETS = {
    "cifar10": (10, 32, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": (100, 32, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "imagenet100": (100, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "imagenet": (1000, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class TwoViews:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


def load_splits(dataset, data, *, pretrain, download=False, image_size=None):
    classes, default_size, mean, std = DATASETS[dataset]
    size = image_size or default_size
    normalize = [T.ToTensor(), T.Normalize(mean, std)]
    train_ops = [T.RandomResizedCrop(size, scale=(0.08, 1.0)), T.RandomHorizontalFlip()]
    if pretrain:
        train_ops += [
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(3 if size == 32 else 23)], p=0.5),
        ]
    training = T.Compose(train_ops + normalize)
    if pretrain:
        training = TwoViews(training)
    eval_ops = [] if size == default_size == 32 else [T.Resize(round(size * 256 / 224)), T.CenterCrop(size)]
    validation = T.Compose(eval_ops + normalize)
    root = Path(data)
    if (root / "train").is_dir() or (root / "val").is_dir() or not dataset.startswith("cifar"):
        train = datasets.ImageFolder(root / "train", training)
        val = datasets.ImageFolder(root / "val", validation)
        if train.class_to_idx != val.class_to_idx or len(train.classes) != classes:
            raise ValueError(f"Expected matching train/val class directories for {classes} classes.")
        if (root / "train").samefile(root / "val"):
            raise ValueError("Training and validation directories must be distinct.")
        return train, val
    source = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[dataset]
    return (source(root, train=True, transform=training, download=download),
            source(root, train=False, transform=validation, download=download))
