import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18, resnet50
from torchvision.models.vision_transformer import VisionTransformer


def build_encoder(name, image_size, patch_size=None):
    if name == "vit_small":
        if not patch_size or patch_size < 1 or image_size % patch_size:
            raise ValueError("Supply a patch size that divides the input size for ViT-Small.")
        encoder = VisionTransformer(image_size=image_size, patch_size=patch_size, num_layers=12,
                                    num_heads=6, hidden_dim=384, mlp_dim=1536)
        encoder.heads = nn.Identity()
        return encoder, 384
    if patch_size is not None:
        raise ValueError("Patch size applies only to ViT-Small.")
    encoder = {"resnet18": resnet18, "resnet50": resnet50}[name](weights=None)
    width = encoder.fc.in_features
    encoder.fc = nn.Identity()
    if image_size == 32:
        # CIFAR stem from solo-learn's BaseMethod.
        encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2, bias=False)
        encoder.maxpool = nn.Identity()
    return encoder, width


class CORE(nn.Module):
    def __init__(self, backbone, feature_dim, num_classes, hidden_dim=2048, output_dim=256):
        super().__init__()
        self.backbone = backbone
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim), nn.BatchNorm1d(output_dim),
        )
        self.online_probe = nn.Linear(feature_dim, num_classes)

    def forward(self, first_view, second_view):
        first = self.backbone(first_view)
        second = self.backbone(second_view)
        z1, z2 = self.projector(first), self.projector(second)
        logits1 = self.online_probe(first.detach())
        logits2 = self.online_probe(second.detach())
        return z1, z2, logits1, logits2


# Adapted from solo-learn's GatherLayer, copyright 2023 solo-learn development team (MIT).
# https://github.com/vturrisi/solo-learn/blob/9187ea39c2c3f43c455ab06664d2b019a9802954/solo/utils/misc.py
class _Gather(torch.autograd.Function):
    """Gather both views in rank order and return the local gradient shard."""

    @staticmethod
    def forward(ctx, views):
        shards = [torch.empty_like(views) for _ in range(dist.get_world_size())]
        dist.all_gather(shards, views.contiguous())
        return torch.cat(shards, dim=0)

    @staticmethod
    def backward(ctx, grad):
        # Each rank contributes gradients for every candidate shard.
        summed = grad.contiguous().clone()
        dist.all_reduce(summed)
        return summed.chunk(dist.get_world_size(), dim=0)[dist.get_rank()].contiguous()


def cross_view_loss(z1, z2, temperature=0.1):
    """Eq. (2), averaging both directions over the opposing view's global batch."""
    if temperature <= 0 or z1.ndim != 2 or z1.shape != z2.shape or z1.size(0) == 0:
        raise ValueError("Use equally sized, nonempty [batch, dim] matrices and a positive temperature.")
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    target = torch.arange(len(z1), device=z1.device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        candidates = _Gather.apply(torch.stack((z1, z2), dim=1))
        first = z1 @ candidates[:, 1].T
        second = z2 @ candidates[:, 0].T
        target = target + dist.get_rank() * len(z1)
    else:
        first = z1 @ z2.T
        second = first.T
    loss_1_to_2 = F.cross_entropy(first / temperature, target)
    loss_2_to_1 = F.cross_entropy(second / temperature, target)
    return (loss_1_to_2 + loss_2_to_1) / 2
