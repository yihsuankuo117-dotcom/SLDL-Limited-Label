"""Shared CIFAR-10 dataset helpers."""

from torchvision import datasets, transforms


def get_cifar10_datasets(root="data", download=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    train_set = datasets.CIFAR10(
        root=root, train=True, download=download, transform=transform
    )
    test_set = datasets.CIFAR10(
        root=root, train=False, download=download, transform=transform
    )
    return train_set, test_set
