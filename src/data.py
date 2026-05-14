"""MNIST and CIFAR-10 loaders."""
from __future__ import annotations

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_loaders(name: str = "mnist", batch_size: int = 128, root: str = "data"):
    if name == "mnist":
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.1307,), (0.3081,))])
        train = datasets.MNIST(root, train=True, download=True, transform=tf)
        test = datasets.MNIST(root, train=False, download=True, transform=tf)
        in_ch = 1
    elif name == "cifar10":
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                      (0.2470, 0.2435, 0.2616))])
        train = datasets.CIFAR10(root, train=True, download=True, transform=tf)
        test = datasets.CIFAR10(root, train=False, download=True, transform=tf)
        in_ch = 3
    else:
        raise ValueError(f"unknown dataset {name}")
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, in_ch
