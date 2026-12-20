import einops
import numpy
import torch
import torch.nn as nn
from torch.nn import PixelUnshuffle
from torch.nn.utils.parametrizations import spectral_norm
import torch.nn.functional as F
from Blocks import DBlock, get_conv_layer




class Temporal(nn.Module):
    def __init__(self):
        super(Temporal, self).__init__()
        self.downsample = torch.nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.space2depth = PixelUnshuffle(downscale_factor=2)
        self.D_1 = DBlock(input_channels=4,output_channels=48,conv_type="3d",first_relu=False)
        self.D_2 = DBlock(input_channels=48, output_channels=96, conv_type="3d", first_relu=False)
        self.drpout = nn.Dropout(0.5,inplace=True)
        self.end_d = nn.Sequential(
            DBlock(input_channels=96,output_channels=192),
            DBlock(input_channels=192, output_channels=384),
            DBlock(input_channels=384,output_channels=768),
            DBlock(input_channels=768,output_channels=768,keep_same_output=True)
        )
        self.Flatten = nn.Flatten(1)
        self.relu = torch.nn.ReLU()
      
        self.end = nn.Sequential(
            torch.nn.BatchNorm1d(768),
            spectral_norm(torch.nn.Linear(768, 1)))

    def forward(self,x):
        x = self.downsample(x)

        x = self.space2depth(x)
        x = torch.permute(x, dims=(0, 2, 1, 3, 4))
        x = self.D_1(x)
        x = self.D_2(x)
        x = torch.permute(x, dims=(0, 2, 1, 3, 4))
        x = einops.rearrange(x,"b t c w h -> (b t) c w h")


        x = self.end_d(x)

        x = torch.sum(self.relu(x),dim=[2,3])

        x = self.end(x)

        # x = einops.rearrange(x,"(b t) n ->b t n",t=2)
        return x







class Spatial(nn.Module):
    def __init__(self):
        super(Spatial, self).__init__()
        self.downSample = nn.AvgPool2d(2)
        self.s2d = PixelUnshuffle(downscale_factor=2)
        self.d = nn.Sequential(
            DBlock(input_channels=4,output_channels=48),
            DBlock(input_channels=48,output_channels=96),
            DBlock(input_channels=96,output_channels=192),
            DBlock(input_channels=192,output_channels=384),
            DBlock(input_channels=384,output_channels=384,keep_same_output=True),
            DBlock(input_channels=384,output_channels=768),
        )

        self.end = nn.Sequential(
            nn.BatchNorm1d(768),
            spectral_norm(nn.Linear(768,1))
        )

        self.relu = torch.nn.ReLU()


    def forward(self,x):
        output = []
        for i in range(x.shape[1]):
            x_ = x[:,i,:,:,:]
            x_ = self.downSample(x_)
            x_ = self.s2d(x_)
            x_ = self.d(x_)


            x_ = torch.sum(self.relu(x_),dim=[2,3])

            x_ =self.end(x_)
            output.append(x_)

        output = torch.stack(output,dim=1)

        return output

class Block(torch.nn.Module):
    def __init__(
        self,
        input_channels: int = 12,
        output_channels: int = 12,
        kernelsize_h_w = 3,
        kernelsize_d=1,
        step=1,
        step_hw=1

    ):

        super().__init__()
        self.step_hw = step_hw
        self.step = step
        self.inchannel = input_channels
        self.outchannel = output_channels
        self.maxpool = nn.MaxPool3d(kernel_size=(kernelsize_d,1,1),stride=(step,2,2))
        self.conv_3x3_3D_1= spectral_norm(nn.Conv3d(in_channels=input_channels,out_channels=input_channels,kernel_size=(1,1,1),stride=(1,1,1)))
        self.conv_3x3_3D_2 = spectral_norm(nn.Conv3d(in_channels=input_channels, out_channels=input_channels, kernel_size=(kernelsize_d,3,3),stride=(step, step_hw, step_hw),padding=(0,1,1)))
        self.conv_3x3_3D_3 = spectral_norm(nn.Conv3d(in_channels=input_channels, out_channels=output_channels, kernel_size=(1,1,1),stride=(1, 1, 1)))
        self.re = spectral_norm(nn.Conv3d(in_channels=input_channels,out_channels=output_channels,kernel_size=(1,1,1),stride=(1,1,1)))
        self.relu = torch.nn.ReLU(True)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (self.outchannel==self.inchannel):
            x_ = x
        else:
            x_ = x
            if(self.step_hw!=1):

                x_ = self.maxpool(x_)

            x_ = self.relu(self.re(x_))

        x = self.relu(self.conv_3x3_3D_1(x))

        x = self.relu(self.conv_3x3_3D_2(x))
        x= self.relu(self.conv_3x3_3D_3(x))

        return x+x_

class time_modify(nn.Module):
    def __init__(self):
        super(time_modify, self).__init__()
        self.s2d = PixelUnshuffle(downscale_factor=2)
        self.Block_1 = Block(input_channels=4,output_channels=48)
        self.Block_2 = Block(input_channels=48, output_channels=48)

        self.Block_3 = Block(input_channels=48, output_channels=96,step_hw=2)
        self.Block_3_1 = Block(input_channels=96, output_channels=96)
        self.Block_4 = Block(input_channels=96, output_channels=192, step_hw=2,kernelsize_d=3)
        self.Block_4_1 = Block(input_channels=192, output_channels=192)
        self.endConv = spectral_norm(nn.Conv3d(in_channels=192,out_channels=192,kernel_size=(3,4,4),stride=(1,4,4)))
        self.endConv2 = spectral_norm(nn.Conv3d(in_channels=192, out_channels=384, kernel_size=(2, 3, 3), stride=(1, 1, 1)))
        # self.Dropout =nn.Dropout(0.5)
        self.avg3d = nn.AvgPool3d((1,6,6))
        self.fc = nn.Linear(384,2)
        self.relu = nn.ReLU(True)
    def forward(self,x):
        x = self.s2d(x)

        x = torch.permute(x, [0, 2, 1, 3, 4])

        x = self.Block_1(x)
        x = self.Block_2(x)
        x = self.Block_2(x)
        x = self.Block_2(x)
        x = self.Block_3(x)
        x= self.Block_3_1(x)
        x = self.Block_3_1(x)
        x = self.Block_3_1(x)
        x = self.Block_4(x)
        x = self.Block_4_1(x)


        x = self.relu(self.endConv(x))

        x = self.relu(self.endConv2(x))

        # x = self.Dropout(x)
        x= self.avg3d(x)

        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)

        return x




class PatchDiscriminator(nn.Module):

    def __init__(self, in_channels=1, base_channels=64, n_layers=3):
        super().__init__()

        layers = []
        # 第一层不做谱归一化
        layers.append(nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        nf = base_channels
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            layers.append(spectral_norm(
                nn.Conv2d(nf_prev, nf, kernel_size=4, stride=2, padding=1)
            ))
            layers.append(nn.LeakyReLU(0.2, inplace=True))

        # 输出 patch map
        layers.append(spectral_norm(
            nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1)
        ))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)  # [B, 1, H', W']



class PatchDiscriminatorSeq(nn.Module):

    def __init__(self, in_channels=1, base_channels=64, n_layers=3):
        super().__init__()
        self.frame_discriminator = PatchDiscriminator(in_channels, base_channels, n_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        outs = []
        for t in range(T):
            frame = x[:, t]  # [B, C, H, W]
            out = self.frame_discriminator(frame)  # [B, 1, H', W']
            outs.append(out.squeeze(1))             # [B, H', W']
        return torch.stack(outs, dim=1)            # [B, T, H', W']
    
    
    
