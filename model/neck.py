import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet as vrn
from torchvision.models import mobilenet as vmn
import torch
class FPN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [128, 256, 512]
        self.lateral3 = nn.Conv2d(channels[0], 256, 1)  # c3  128
        self.lateral4 = nn.Conv2d(channels[1], 256, 1)  # c4  256
        self.lateral5 = nn.Conv2d(channels[2], 256, 1)  # c5  512
        self.pyramid6 = nn.Conv2d(channels[2], 256, 3, stride=2, padding=1)
        self.pyramid7 = nn.Conv2d(256, 256, 3, stride=2, padding=1)
        self.smooth3 = nn.Conv2d(256, 128, 3, padding=1)
        self.smooth4 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth5 = nn.Conv2d(256, 512, 3, padding=1)
    def forward(self, input):
        c3 = input[0]
        c4 = input[1]
        c5 = input[2]
        m3 = self.lateral3(c3)
        m4 = self.lateral4(c4)
        m5 = self.lateral5(c5)
        m4 = F.interpolate(m5, scale_factor=2) + m4
        m3 = F.interpolate(m4, scale_factor=2) + m3
        p3 = self.smooth3(m3)
        p4 = self.smooth4(m4)
        p5 = self.smooth5(m5)
        return [p3, p4, p5]
