import torch
import torch.nn as nn
import torch.nn.functional as F
class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, dilation_rates=(6, 12, 18)):
        super(ASPP, self).__init__()
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv_d6 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation_rates[0],
                                 dilation=dilation_rates[0])
        self.conv_d12 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation_rates[1],
                                  dilation=dilation_rates[1])
        self.conv_d18 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation_rates[2],
                                  dilation=dilation_rates[2])
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.out_conv = nn.Conv2d(out_channels * 5, out_channels, kernel_size=1)

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        conv1x1 = self.conv1x1(x)
        conv_d6 = self.conv_d6(x)
        conv_d12 = self.conv_d12(x)
        conv_d18 = self.conv_d18(x)
        global_avg_pool = self.global_avg_pool(x)
        global_avg_pool = F.interpolate(global_avg_pool, size=(h, w), mode='bilinear', align_corners=True)
        out = torch.cat([conv1x1, conv_d6, conv_d12, conv_d18, global_avg_pool], dim=1)
        out = self.out_conv(out)
        return out

