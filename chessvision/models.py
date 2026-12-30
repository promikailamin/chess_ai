"""Small CNNs. Only Conv/BN/ReLU/Linear/Resize so INT8 conversion stays clean."""
import torch
import torch.nn.functional as F
from torch import nn


def conv(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU())


def sep(i, o, s=1):
    return nn.Sequential(conv(i, i, 3, s, i), conv(i, o, 1))


class SquareNet(nn.Module):
    """One square (3x72x48) -> 13 classes."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(3, 32, s=2), sep(32, 64), sep(64, 96, 2), sep(96, 96),
                                  sep(96, 160, 2), sep(160, 160), sep(160, 256, 2), conv(256, 48, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 5 * 3, 128), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(128, 13))

    def forward(self, x):
        return self.head(self.body(x))


class LocatorNet(nn.Module):
    """Screenshot (3x256x256) -> 2 corner heatmaps (64x64): top-left, bottom-right."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Sequential(conv(3, 16, s=2), sep(16, 32, 2))        # 64
        self.c2 = nn.Sequential(sep(32, 64, 2), sep(64, 64))             # 32
        self.c3 = nn.Sequential(sep(64, 96, 2), sep(96, 96))             # 16
        self.c4 = nn.Sequential(sep(96, 128, 2), sep(128, 128))          # 8
        self.l3, self.l2, self.l1 = conv(128, 96, 1), conv(96, 64, 1), conv(64, 32, 1)
        self.s3, self.s2, self.s1 = sep(96, 96), sep(64, 64), sep(32, 32)
        self.out = nn.Conv2d(32, 2, 1)

    def forward(self, x):
        a = self.c1(x)
        b = self.c2(a)
        c = self.c3(b)
        d = self.c4(c)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        c = self.s3(c + up(self.l3(d)))
        b = self.s2(b + up(self.l2(c)))
        a = self.s1(a + up(self.l1(b)))
        return self.out(a)


class OrientNet(nn.Module):
    """Corner crop (3x32x32) -> shows '1', shows '8', or no digit."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 16, s=2), conv(16, 32, s=2), conv(32, 64, s=2),
                                 nn.Flatten(), nn.Linear(64 * 4 * 4, 3))

    def forward(self, x):
        return self.net(x)


NETS = {"locator": (LocatorNet, (3, 256, 256)), "squares": (SquareNet, (3, 72, 48)),
        "orient": (OrientNet, (3, 32, 32))}
