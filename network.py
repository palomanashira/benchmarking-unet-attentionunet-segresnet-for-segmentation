"""Model definitions for the segmentation benchmark.

``UNet`` is a small hand-written 3D U-Net (the architecture the checkpoints in
``results/`` were trained with). ``AttentionUNet`` and ``SegResNet`` are thin
wrappers around the MONAI implementations, kept here so all three models can
be built through one ``build_model`` factory.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import AttentionUnet as MonaiAttentionUnet
from monai.networks.nets import SegResNet as MonaiSegResNet


class UNet(nn.Module):
    """Hand-written 3D U-Net, single foreground channel output (pre-sigmoid logits).

    Attribute names below match the checkpoints already on disk
    (``conv1``..``conv5``, ``deconv1``..``deconv4``, ``flow1``) so those
    checkpoints still load with ``load_state_dict``. ``flow1`` is the final
    1x1x1-receptive-field conv producing the segmentation logits; the name is
    a holdover from the registration codebase this was adapted from (where
    the equivalent layer predicted a velocity field), not a reflection of
    what it does here.
    """

    def __init__(self, C_in=1, C_hid=(8, 16, 32, 64, 128), K=3):
        super().__init__()

        self.conv1 = nn.Conv3d(C_in, C_hid[0], kernel_size=K, stride=2, padding=K // 2)
        self.in1 = nn.InstanceNorm3d(C_hid[0], affine=True)

        self.conv2 = nn.Conv3d(C_hid[0], C_hid[1], kernel_size=K, stride=2, padding=K // 2)
        self.in2 = nn.InstanceNorm3d(C_hid[1], affine=True)

        self.conv3 = nn.Conv3d(C_hid[1], C_hid[2], kernel_size=K, stride=2, padding=K // 2)
        self.in3 = nn.InstanceNorm3d(C_hid[2], affine=True)

        self.conv4 = nn.Conv3d(C_hid[2], C_hid[3], kernel_size=K, stride=2, padding=K // 2)
        self.in4 = nn.InstanceNorm3d(C_hid[3], affine=True)

        self.conv5 = nn.Conv3d(C_hid[3], C_hid[4], kernel_size=K, stride=1, padding=K // 2)
        self.in5 = nn.InstanceNorm3d(C_hid[4], affine=True)

        self.deconv4 = nn.Conv3d(C_hid[4] + C_hid[3], C_hid[3], kernel_size=K, stride=1, padding=K // 2)
        self.in_de4 = nn.InstanceNorm3d(C_hid[3], affine=True)

        self.deconv3 = nn.Conv3d(C_hid[3] + C_hid[2], C_hid[2], kernel_size=K, stride=1, padding=K // 2)
        self.in_de3 = nn.InstanceNorm3d(C_hid[2], affine=True)

        self.deconv2 = nn.Conv3d(C_hid[2] + C_hid[1], C_hid[1], kernel_size=K, stride=1, padding=K // 2)
        self.in_de2 = nn.InstanceNorm3d(C_hid[1], affine=True)

        self.deconv1 = nn.Conv3d(C_hid[1] + C_hid[0], C_hid[0], kernel_size=K, stride=1, padding=K // 2)
        self.in_de1 = nn.InstanceNorm3d(C_hid[0], affine=True)

        # final 1-channel conv producing segmentation logits
        self.flow1 = nn.Conv3d(C_hid[0], 1, kernel_size=K, stride=1, padding=K // 2)
        nn.init.normal_(self.flow1.weight, 0, 1e-5)
        nn.init.constant_(self.flow1.bias, 0.0)

        self.upsample = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)

    def forward(self, x):
        x1 = F.leaky_relu(self.in1(self.conv1(x)), 0.2)
        x2 = F.leaky_relu(self.in2(self.conv2(x1)), 0.2)
        x3 = F.leaky_relu(self.in3(self.conv3(x2)), 0.2)
        x4 = F.leaky_relu(self.in4(self.conv4(x3)), 0.2)
        x5 = F.leaky_relu(self.in5(self.conv5(x4)), 0.2)

        x = torch.cat([x5, x4], dim=1)
        x = F.leaky_relu(self.in_de4(self.deconv4(x)), 0.2)

        x = self.upsample(x)
        x = torch.cat([x, x3], dim=1)
        x = F.leaky_relu(self.in_de3(self.deconv3(x)), 0.2)

        x = self.upsample(x)
        x = torch.cat([x, x2], dim=1)
        x = F.leaky_relu(self.in_de2(self.deconv2(x)), 0.2)

        x = self.upsample(x)
        x = torch.cat([x, x1], dim=1)
        x = F.leaky_relu(self.in_de1(self.deconv1(x)), 0.2)

        x = self.upsample(x)
        return self.flow1(x)


def build_model(name: str) -> nn.Module:
    """Build one of the three benchmarked models by name."""
    name = name.lower()
    if name == "unet":
        return UNet()
    if name == "attention_unet":
        return MonaiAttentionUnet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(8, 16, 32, 64, 128),
            strides=(2, 2, 2, 2, 1),
        )
    if name == "segresnet":
        return MonaiSegResNet(
            spatial_dims=3,
            init_filters=8,
            in_channels=1,
            out_channels=1,
            act="leakyrelu",
            norm="instance",
            use_conv_final=True,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )
    raise ValueError(f"Unknown model '{name}'. Choose one of: unet, attention_unet, segresnet.")
