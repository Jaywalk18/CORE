import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

import main_pretrain as pretrain
from core.lars import LARS
from core.model import CORE, build_encoder, cross_view_loss


class PaperProtocolTests(unittest.TestCase):
    def test_changing_labels_only_changes_the_online_probe(self):
        rng = torch.Generator().manual_seed(7)
        views = torch.randn(8, 2, 5, generator=rng)
        labels = torch.arange(len(views))

        def run(output, labels):
            training = list(zip(zip(views[:, 0], views[:, 1]), labels))
            validation = list(zip(views[:, 0], labels))
            args = pretrain.parse_args(["--dataset", "cifar10", "--data", ".", "--output", str(output),
                                        "--epochs", "1", "--batch-size", "4", "--workers", "0",
                                        "--hidden-dim", "12", "--output-dim", "6"])
            torch.manual_seed(19)
            encoder = nn.Linear(5, 8)
            initial = encoder.weight.detach().clone()
            with patch.object(pretrain, "build_encoder", return_value=(encoder, 8)), \
                    patch.object(pretrain, "load_splits", return_value=(training, validation)):
                pretrain.train(args, rank=0, world=1, device=torch.device("cpu"))
            self.assertFalse(torch.equal(initial, encoder.weight))
            metrics = json.loads((output / "metrics.jsonl").read_text())
            self.assertGreater(metrics["train_seconds"], 0)
            self.assertAlmostEqual(metrics["train_images_per_second"] * metrics["train_seconds"], 8)
            self.assertIsNone(metrics["peak_cuda_allocated_mib"])
            return torch.load(output / "last.pt", weights_only=True)

        with tempfile.TemporaryDirectory() as tmp:
            original = run(Path(tmp) / "original", labels)
            relabeled = run(Path(tmp) / "relabeled", (labels + 1) % 10)
        for module in ("backbone", "projector"):
            for key, tensor in original[module].items():
                torch.testing.assert_close(tensor, relabeled[module][key], rtol=0, atol=0)
        self.assertFalse(torch.equal(original["online_probe"]["weight"], relabeled["online_probe"]["weight"]))

    def test_equation_two_matches_both_values_and_gradients(self):
        rng = torch.Generator().manual_seed(12)
        z1, z2 = [torch.randn(7, 5, generator=rng, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        scores = F.normalize(z1) @ F.normalize(z2).T / 0.1
        forward = (scores.logsumexp(1) - scores.diagonal()).mean()
        reverse = (scores.logsumexp(0) - scores.diagonal()).mean()
        self.assertGreater(abs((forward - reverse).item()), 1e-4)
        expected = (forward + reverse) / 2
        actual = cross_view_loss(z1, z2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, cross_view_loss(z2, z1))
        for got, want in zip(torch.autograd.grad(actual, (z1, z2)), torch.autograd.grad(expected, (z1, z2))):
            torch.testing.assert_close(got, want)

    def test_one_shared_encoder_processes_each_view_once(self):
        class Encoder(nn.Linear):
            pass

        encoder = Encoder(5, 8)
        model = CORE(encoder, 8, 10, hidden_dim=12, output_dim=6)
        self.assertEqual([m for m in model.modules() if isinstance(m, Encoder)], [encoder])
        seen = []
        hook = encoder.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
        first, second = torch.randn(4, 5), torch.randn(4, 5)
        try:
            _, _, logits1, logits2 = model(first, second)
        finally:
            hook.remove()
        self.assertEqual([id(x) for x in seen], [id(first), id(second)])
        (logits1.sum() + logits2.sum()).backward()
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.projector.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.online_probe.parameters()))

    def test_imagenet_recipe(self):
        args = pretrain.parse_args(["--dataset", "imagenet", "--data", ".", "--output", "unused"])
        self.assertEqual((args.backbone, args.epochs, args.batch_size), ("resnet50", 100, 1024))
        self.assertEqual((args.temperature, args.warmup_epochs), (0.1, 10))
        self.assertEqual(pretrain.per_rank_batch_size(args.batch_size, 4), 256)
        encoder, width = build_encoder(args.backbone, image_size=224)
        model = CORE(encoder, width, 1000, args.hidden_dim, args.output_dim)
        widths = [(layer.in_features, layer.out_features) for layer in model.projector if isinstance(layer, nn.Linear)]
        self.assertEqual(widths, [(2048, 2048), (2048, 2048), (2048, 256)])
        encoder_opt, probe_opt = pretrain.build_optimizers(model, args.batch_size)
        self.assertIsInstance(encoder_opt, LARS)
        group = encoder_opt.param_groups[0]
        self.assertAlmostEqual(group["lr"], 1.2)
        self.assertEqual(group["weight_decay"], 1e-6)
        self.assertEqual(set(group["params"]), set(model.backbone.parameters()) | set(model.projector.parameters()))
        self.assertEqual(set(probe_opt.param_groups[0]["params"]), set(model.online_probe.parameters()))


if __name__ == "__main__":
    unittest.main()
