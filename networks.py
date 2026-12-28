"""Small CPU comparison networks. No pretrained weights."""

from torch import nn, cat
from train import Net


def conv(a, b, k=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, bias=False, groups=groups),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.body = nn.Sequential(
            conv(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        return x + self.body(x)


class Dense(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a = conv(n, n // 2)
        self.b = conv(n + n // 2, n // 2)
        self.compress = conv(n * 2, n, 1)

    def forward(self, x):
        z = cat([x, self.a(x)], 1)
        return self.compress(cat([z, self.b(z)], 1))


class MBConv(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.body = nn.Sequential(conv(n, n * 2, 1), conv(n * 2, n * 2, groups=n * 2))
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n * 2, n // 2, 1),
            nn.SiLU(),
            nn.Conv2d(n // 2, n * 2, 1),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(n * 2, n, 1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        z = self.body(x)
        return x + self.project(z * self.gate(z))


def network(arch):
    net = Net()
    if arch != "cnn":
        block = {"residual": Residual, "dense": Dense, "mbconv": MBConv}[arch]
        net.features = nn.Sequential(
            conv(1, 12, stride=2),
            conv(12, 16, stride=2),
            block(16),
            conv(16, 32, stride=2),
            block(32),
            conv(32, 64, 1),
        )
    return net
