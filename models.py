import torch
import torch.nn as nn
import torchvision.models as models
    
class DoubleConv(nn.Module):
    """(Conv3d => BatchNorm3d => ReLU) * 2 + Dropout"""
    def __init__(self, in_channels, out_channels, dropout_prob=0.0):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),  # BatchNorm after Conv
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),  # BatchNorm after Conv
            nn.ReLU(inplace=True),
            #nn.Dropout3d(p=dropout_prob)  # Dropout3d layer
        )

    def forward(self, x):
        return self.double_conv(x)

class CycleGAN_generator_sim_to_noise(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=16):
        super(CycleGAN_generator_sim_to_noise, self).__init__()
        
        # Downsample
        self.e1 = nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1)
        self.e2 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 2))
        self.e3 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 4))
        self.e4 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 8))
        self.e5 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 8, ngf * 16, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 16))

        # Upsample

        self.d3 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 8))
        self.d4 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 16, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 4))
        self.d5 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 8, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 2))
        self.d6 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 4, ngf, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf))
        self.d7 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 2, output_nc, kernel_size=4, stride=2, padding=1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        # x  1, 128, 128
        e1 = self.e1(x) # 16, 64, 64
        e2 = self.e2(e1) # 32, 32, 32
        e3 = self.e3(e2) # 64, 16, 16
        e4 = self.e4(e3) # 128, 8, 8
        e5 = self.e5(e4) # 256, 4, 4


        d3_ = self.d3(e5) # 128, 8, 8
        d3 = torch.cat([d3_, e4], dim=1) # 256, 8, 8
        d4_ = self.d4(d3) # 64, 16, 16
        d4 = torch.cat([d4_, e3], dim=1) #128, 16, 16
        d5_ = self.d5(d4) # 32, 32, 32
        d5 = torch.cat([d5_, e2], dim=1) # 64, 32, 32
        d6_ = self.d6(d5) # 16, 64, 64
        d6 = torch.cat([d6_, e1], dim=1) # 32, 64, 64
        d7 = self.d7(d6) # 1, 128, 128
        
        # Output
        o1 = self.sigmoid(d7)
        
        return o1
    
    def freeze_encoder(self):
        for param in self.e1.parameters():
            param.requires_grad = True
        for param in self.e2.parameters():
            param.requires_grad = True
        for param in self.e3.parameters():
            param.requires_grad = False
        for param in self.e4.parameters():
            param.requires_grad = False
        for param in self.e5.parameters():
            param.requires_grad = False
    
class MultisliceSurrogate(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, dropout_prob=0.4, depth_size=256):
        super(MultisliceSurrogate, self).__init__()
        self.inc = DoubleConv(in_channels, 32, dropout_prob)  # Use 16 filters
        self.down1 = nn.Sequential(
            nn.AvgPool3d(2),
            DoubleConv(32, 64, dropout_prob)  # 32 filters
        )
        self.down2 = nn.Sequential(
            nn.AvgPool3d(2),
            DoubleConv(64, 128, dropout_prob)  # 64 filters
        )
        self.down3 = nn.Sequential(
            nn.AvgPool3d(2),
            DoubleConv(128, 256, dropout_prob)  # 128 filters
        )
        
        # Expanding path
        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2),
            DoubleConv(256, 128, dropout_prob)  # 64 filters for upsample
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2),
            DoubleConv(128, 64, dropout_prob)  # 32 filters for upsample
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2),
            DoubleConv(64, 32, dropout_prob)  # 16 filters for upsample
        )
        
        self.outc = nn.Conv3d(32, out_channels, kernel_size=1)

        self.depth_conv = nn.Conv3d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(depth_size, 1, 1),
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, x):
        # Contracting path
        x1 = self.inc(x)        # [B, 16, D, H, W]
        x2 = self.down1(x1)     # [B, 32, D/2, H/2, W/2]
        x3 = self.down2(x2)     # [B, 64, D/4, H/4, W/4]
        x4 = self.down3(x3)     # [B, 128, D/8, H/8, W/8]

        # Expanding path
        x = self.up3[0](x4)     # Up-conv: [B, 64, D/4, H/4, W/4]
        x = torch.cat([x, x3], dim=1)  # Concatenate
        x = self.up3[1](x)      # DoubleConv

        x = self.up2[0](x)      # Up-conv: [B, 32, D/2, H/2, W/2]
        x = torch.cat([x, x2], dim=1)
        x = self.up2[1](x)

        x = self.up1[0](x)      # Up-conv: [B, 16, D, H, W]
        x = torch.cat([x, x1], dim=1)
        x = self.up1[1](x)

        x = self.outc(x)        # Output conv: [B, out_channels, D, H, W]

        # Sum along the depth dimension (z-axis)
        x = self.depth_conv(x)
        x = x.squeeze(2)
        x = x.permute(0,1,3,2)
        return x
    
class UNet_size_estimator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=16):
        super(UNet_size_estimator, self).__init__()
        
        # Downsample
        self.e1 = nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1)
        self.e2 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 2))
        self.e3 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 4))
        self.e4 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 8),
                               # nn.Dropout(0.5)
                               )
        self.e5 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 8),
                               # nn.Dropout(0.5)
                               )

        # Upsample

        self.d3 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 8),
                                #nn.Dropout(0.5)
                                )
        self.d4 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 16, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 4),
                                #nn.Dropout(0.5)
                                )
        self.d5 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 8, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf * 2))
        self.d6 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 4, ngf, kernel_size=4, stride=2, padding=1),
                                nn.BatchNorm2d(ngf))
        self.d7 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1))
        

        self.final_conv = nn.Conv2d(ngf, 1, kernel_size=1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.output = nn.Sigmoid()


    def forward(self, x):
        # Encoder
        e1 = self.e1(x) # 64
        e2 = self.e2(e1) # 128
        e3 = self.e3(e2) # 256
        e4 = self.e4(e3) # 512
        e5 = self.e5(e4) # 512

        d3_ = self.d3(e5) 
        d3 = torch.cat([d3_, e4], dim=1) #256
        d4_ = self.d4(d3)
        d4 = torch.cat([d4_, e3], dim=1) #128
        d5_ = self.d5(d4)
        d5 = torch.cat([d5_, e2], dim=1)
        d6_ = self.d6(d5)
        d6 = torch.cat([d6_, e1], dim=1)
        d7 = self.d7(d6)
        
        # Output
        o1 = self.final_conv(d7)  # [B, 1, H, W]
        o1 = self.avg_pool(o1)    # [B, 1, 1, 1]
        o1 = o1.view(o1.size(0), -1)  # [B, 1]
        o1 = self.output(o1)      # Apply sigmoid to get values in [0, 1]
        o1 = o1.view(-1)  # Now o1 has shape [batch_size]
        return o1
    
class ResNet50SizeEstimator(nn.Module):
    """ResNet-18-based network for estimating nanoparticle sizes from images."""
    def __init__(self, input_nc, output_nc=1):
        """
        Args:
            input_nc (int): Number of input image channels.
            output_nc (int): Number of output channels (1 for regression).
        """
        super(ResNet50SizeEstimator, self).__init__()
        self.input_nc = input_nc

        # Load ResNet-50 model
        resnet50 = models.resnet50(pretrained=False)

        # Remove the last fully connected layer
        self.resnet50 = nn.Sequential(*list(resnet50.children())[:-1])

        # make sure input_nc = 1
        self.resnet50[0] = nn.Conv2d(input_nc, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Add a new fully connected layer for regression
        self.fc = nn.Linear(2048, output_nc)

    def forward(self, x):
        """Defines the forward pass of the network."""
        x = self.resnet50(x)
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.fc(x)
        x = x.view(-1)  # Reshape to [batch_size]
        return x
    
class ResNet18SizeEstimator(nn.Module):
    """ResNet-18-based network for estimating nanoparticle sizes from images."""
    def __init__(self, input_nc, output_nc=1):
        """
        Args:
            input_nc (int): Number of input image channels.
            output_nc (int): Number of output channels (1 for regression).
        """
        super(ResNet18SizeEstimator, self).__init__()
        self.input_nc = input_nc

        # Load ResNet-18 model
        resnet18 = models.resnet18(weights=None)

        # Remove the last fully connected layer
        self.resnet18 = nn.Sequential(*list(resnet18.children())[:-1])

        # make sure input_nc = 1
        self.resnet18[0] = nn.Conv2d(input_nc, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Add a new fully connected layer for regression
        self.fc = nn.Linear(512, output_nc)

    def forward(self, x):
        """Defines the forward pass of the network."""
        x = self.resnet18(x)
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.fc(x)
        x = x.view(-1)  # Reshape to [batch_size]
        return x