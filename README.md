# CORE

**Less Is More: Minimal Components for Contrastive Learning Delivering Superior Accuracy and Efficiency**

Tianjian Zhou, Yishan Li, Lixin Zhan, Jie Jiang · IEEE Transactions on Neural Networks and Learning Systems, 2026. [Paper](https://doi.org/10.1109/TNNLS.2026.3726311)

CORE encodes two augmented views with a shared encoder and projector, then averages the two directions of the cross-view contrastive loss.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="Pipeline comparison: common contrastive learning components above and CORE’s four training stages below">
</p>

## Setup

Use Python 3.10+ and a PyTorch build for your hardware.

```bash
pip install -r requirements.txt
```

## Datasets

```bash
python data/prepare.py cifar10 datasets
python data/prepare.py cifar100 datasets
```

For ImageNet, place the ILSVRC 2012 training, validation and devkit archives in `archives/`. The second command selects the 100-class subset. [ILSVRC downloads](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php)

```bash
python data/prepare.py imagenet archives datasets/imagenet
python data/prepare.py imagenet100 datasets/imagenet datasets/imagenet100
```

## Run

Pretrain on CIFAR-10 and fit a linear classifier on the frozen encoder.

```bash
python main_pretrain.py --dataset cifar10 --data datasets --output runs/cifar10
python main_linear.py --checkpoint runs/cifar10/last.pt --dataset cifar10 --data datasets --output runs/cifar10-linear
```

Pretrain on ImageNet with four GPUs and a global batch of 1024.

```bash
torchrun --standalone --nproc-per-node=4 main_pretrain.py --dataset imagenet --data datasets/imagenet --output runs/imagenet
```

## Citation and license

The LARS optimizer and differentiable feature gathering are adapted from solo-learn (Turrisi da Costa et al., JMLR 2022). Its LARS implementation derives from Lightning Bolts. [solo-learn](https://github.com/vturrisi/solo-learn) · [Citation metadata](CITATION.cff) · [MIT](LICENSE) · [Lightning Bolts license](licenses/Lightning-Bolts.txt)
