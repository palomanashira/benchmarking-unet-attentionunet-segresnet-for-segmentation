import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    
    def __init__(self, C_in=1, C_hid=[8,16,32,64,128], K=3):
        super(UNet, self).__init__()

        # ----- convolutional encoder -----
        self.conv1 = nn.Conv3d(in_channels=C_in, out_channels=C_hid[0],
                               kernel_size=K, stride=2, padding=K//2)
        self.in1   = nn.InstanceNorm3d(C_hid[0], affine=True)

        self.conv2 = nn.Conv3d(in_channels=C_hid[0], out_channels=C_hid[1],
                               kernel_size=K, stride=2, padding=K//2)
        self.in2   = nn.InstanceNorm3d(C_hid[1], affine=True)

        self.conv3 = nn.Conv3d(in_channels=C_hid[1], out_channels=C_hid[2],
                               kernel_size=K, stride=2, padding=K//2)
        self.in3   = nn.InstanceNorm3d(C_hid[2], affine=True)

        self.conv4 = nn.Conv3d(in_channels=C_hid[2], out_channels=C_hid[3],
                               kernel_size=K, stride=2, padding=K//2)
        self.in4   = nn.InstanceNorm3d(C_hid[3], affine=True)

        self.conv5 = nn.Conv3d(in_channels=C_hid[3], out_channels=C_hid[4],
                               kernel_size=K, stride=1, padding=K//2)
        self.in5   = nn.InstanceNorm3d(C_hid[4], affine=True)
        
        # ----- convolutional decoder -----
        self.deconv4 = nn.Conv3d(in_channels=C_hid[4]+C_hid[3],
                                 out_channels=C_hid[3], kernel_size=K,
                                 stride=1, padding=K//2)
        self.in_de4  = nn.InstanceNorm3d(C_hid[3], affine=True)

        self.deconv3 = nn.Conv3d(in_channels=C_hid[3]+C_hid[2],
                                 out_channels=C_hid[2], kernel_size=K,
                                 stride=1, padding=K//2)
        self.in_de3  = nn.InstanceNorm3d(C_hid[2], affine=True)

        self.deconv2 = nn.Conv3d(in_channels=C_hid[2]+C_hid[1], 
                                 out_channels=C_hid[1], kernel_size=K,
                                 stride=1, padding=K//2)
        self.in_de2  = nn.InstanceNorm3d(C_hid[1], affine=True)

        self.deconv1 = nn.Conv3d(in_channels=C_hid[1]+C_hid[0],
                                 out_channels=C_hid[0], kernel_size=K,
                                 stride=1, padding=K//2)
        self.in_de1  = nn.InstanceNorm3d(C_hid[0], affine=True)
        
        # ----- velocity field prediction -----
        self.flow1 = nn.Conv3d(in_channels=C_hid[0], out_channels=1,
                               kernel_size=K, stride=1, padding=K//2)
        
        nn.init.normal_(self.flow1.weight, 0, 1e-5)
        nn.init.constant_(self.flow1.bias, 0.0)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear',
                              align_corners=False)

        # self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # encode
        x1 = F.leaky_relu(self.in1(self.conv1(x)), 0.2)
        x2 = F.leaky_relu(self.in2(self.conv2(x1)), 0.2)
        x3 = F.leaky_relu(self.in3(self.conv3(x2)), 0.2)
        x4 = F.leaky_relu(self.in4(self.conv4(x3)), 0.2)
        x5 = F.leaky_relu(self.in5(self.conv5(x4)), 0.2)

        # decode
        x = torch.cat([x5, x4], dim=1)
        x = F.leaky_relu(self.in_de4(self.deconv4(x)), 0.2)

        x = self.up(x)
        x = torch.cat([x, x3], dim=1)
        x = F.leaky_relu(self.in_de3(self.deconv3(x)), 0.2)
        
        x = self.up(x)
        x = torch.cat([x, x2], dim=1)
        x = F.leaky_relu(self.in_de2(self.deconv2(x)), 0.2)

        x = self.up(x)
        x = torch.cat([x, x1], dim=1)
        x = F.leaky_relu(self.in_de1(self.deconv1(x)), 0.2)

        x = self.up(x)
        label = self.flow1(x)
        # label = self.sigmoid(x)
        return label
