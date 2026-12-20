# -*- coding: utf-8 -*-
from typing import Union, List
import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch.nn.functional as F
from torch.nn import PixelUnshuffle
from torch.nn.utils.parametrizations import spectral_norm
from Blocks import  attblock
from Attention import AttentionLayer
from Blocks import My_GRU, GBlock, UpsampleGBlock
from climate_crossformer import ClimateFeatureExtractor
from spade import SPADE


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()

        padding = kernel_size // 2 if dilation == 1 else dilation
        self.conv = spectral_norm(nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False))
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.LeakyReLU = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DownConvBNReLU(ConvBNReLU):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.down_flag = flag
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.down_flag:
            x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        return self.LeakyReLU(self.conv(x))


class UpConvBNReLU(ConvBNReLU):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.up_flag = flag

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        
        if self.up_flag:
            x1 = F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=False)
        x=self.conv(torch.cat([x1, x2], dim=1))
        x=self.LeakyReLU(x)
        return x


class RSU(nn.Module):
    def __init__(self, height: int, in_ch: int, mid_ch: int, out_ch: int, use_spade=False):
        super().__init__()
        
        
        self.use_spade = use_spade
        if self.use_spade:
            self.spade = SPADE(norm_nc=out_ch)  # out_ch 是最终输出通道
            
            
            
        assert height >= 2
        self.conv_in = ConvBNReLU(in_ch, out_ch)

        encode_list = [DownConvBNReLU(out_ch, mid_ch, flag=False)]
        decode_list = [UpConvBNReLU(mid_ch * 2, mid_ch, flag=False)]
        for i in range(height - 2):
            encode_list.append(DownConvBNReLU(mid_ch, mid_ch))
            decode_list.append(UpConvBNReLU(mid_ch * 2, mid_ch if i < height - 3 else out_ch))
                          
        encode_list.append(ConvBNReLU(mid_ch, mid_ch, dilation=2))
        self.encode_modules = nn.ModuleList(encode_list)
        self.decode_modules = nn.ModuleList(decode_list)
        
    def forward(self, x: torch.Tensor,y=None) -> torch.Tensor:   # y.shape: [2,1,256,256]
        x_in = self.conv_in(x)

        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for i, m in enumerate(self.decode_modules):
            
            x2 = encode_outputs.pop()   # x2编码器的对应层，concat
            x = m(x, x2)
            
            # 在最后一层 decode 后应用 SPADE
            if self.use_spade and i == len(self.decode_modules) - 1 and y is not None:
                x = self.spade(x, y)
        
        return x + x_in

class RSU4F(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int,use_spade=False):
        super().__init__()
        
        self.use_spade = use_spade
        if self.use_spade:
            self.spade = SPADE(norm_nc=out_ch)  # out_ch 是最终输出通道
        
        self.conv_in = ConvBNReLU(in_ch, out_ch)
        self.encode_modules = nn.ModuleList([ConvBNReLU(out_ch, mid_ch),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=8)])

        self.decode_modules = nn.ModuleList([ConvBNReLU(mid_ch * 2, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch * 2, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch * 2, out_ch)])

  
    def forward(self, x: torch.Tensor,y=None) -> torch.Tensor:
        x_in = self.conv_in(x)
        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)
        x = encode_outputs.pop()
        for i, m in enumerate(self.decode_modules):
            x2 = encode_outputs.pop()
            x = m(torch.cat([x, x2], dim=1))
            
            # 在最后一层 decode 后应用 SPADE
            if self.use_spade and i == len(self.decode_modules) - 1 and y is not None:
                x = self.spade(x, y)

        return x + x_in


class U2Net(nn.Module):
    def __init__(self, cfg: dict, out_ch: int = 1,device='cuda:0',frames = 10):
        super().__init__()
        assert "encode" in cfg
        assert "decode" in cfg
        self.encode_num = len(cfg["encode"])

        encode_list = []
        side_list = []
        for c in cfg["encode"]:
            # c: [height, in_ch, mid_ch, out_ch, RSU4F, side]
            assert len(c) == 6
            encode_list.append(RSU(*c[:4]) if c[4] is False else RSU4F(*c[1:4]))



            if c[5] is True:
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.encode_modules = nn.ModuleList(encode_list)


        self.convGRU6 = My_GRU(
            input_channels=1024,
            output_channels=512,
            kernel_size=3,
        )

        self.convGRU6_ = My_GRU(
            input_channels=1024,
            output_channels=512,
            kernel_size=3,
        )
        self.convGRU5 = My_GRU(
            input_channels=512,
            output_channels=256,
            kernel_size=3,
        )
        self.convGRU4 = My_GRU(
            input_channels=256,
            output_channels=128,
            kernel_size=3,
        )
        self.convGRU3 = My_GRU(
            input_channels=128,
            output_channels=64,
            kernel_size=3,
        )
        self.gru_conv_6_1x1 = spectral_norm(
            torch.nn.Conv2d(
                in_channels=64, out_channels=32, kernel_size=(1, 1)
            )
        )
        

        self.g_6 = GBlock(input_channels=32, output_channels=32)
        self.g_6up=UpsampleGBlock(input_channels=32,output_channels=64)
        #
        # self.att = AttentionLayer(input_channels=32, output_channels=32)
        self.end = nn.Sequential( torch.nn.ReLU()
                                 , spectral_norm(
                torch.nn.Conv2d(
                    in_channels=64,
                    out_channels=1,
                    kernel_size=(1, 1),
                )
            ))


        
        
        self.final_activation = nn.Sigmoid()  
        self.maxPool = nn.MaxPool2d(kernel_size=2)
        self.space2depth = PixelUnshuffle(downscale_factor=2)
        
        
        self.decode5 = RSU4F(in_ch=1024,mid_ch=256,out_ch=512,use_spade=True)
        self.decode4 = RSU(height=4,in_ch=1024,mid_ch=256,out_ch=512,use_spade=True)
        self.decode3 = RSU(height=4, in_ch=1024, mid_ch=128, out_ch=256,use_spade=True)
        self.decode2 = RSU(height=5, in_ch=512, mid_ch=64, out_ch=128,use_spade=True)
        self.decode1 = RSU(height=6, in_ch=256, mid_ch=32, out_ch=64,use_spade=True)
        self.decode0 = RSU(height=7, in_ch=128, mid_ch=16, out_ch=64,use_spade=True)
        self.device = device
        self.att = attblock()
        self.frames = frames    
        self.reduce_zsp = nn.Conv2d(640, 512, kernel_size=1)
        climate_cfg = {
            'seg_len': 8,
            'd_model': 128,
            'e_blocks': 3,
            'win_size': 2,
            'n_heads': 4,
            'd_ff': 512,
            'block_depth': 1,
            'dropout': 0.1
        }
        
        self.climate_encoder = ClimateFeatureExtractor(**climate_cfg)
        


    def forward(self, x: torch.Tensor,climate: torch.Tensor, y: torch.Tensor):

        x = self.space2depth(x)  
        encode_outputs = []
        for i, m in enumerate(self.encode_modules):
            x = m(x)
            encode_outputs.append(x)
            if i != self.encode_num - 1:
                x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        # 元
        Z_sp = self.att(x)
   
        
        
        B, D, T, H, W = climate.shape

        climate_input = climate.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, D)  
        climate_feat = self.climate_encoder(climate_input) 
        climate_feat = climate_feat.mean(dim=1).mean(dim=1) 
        climate_feat = climate_feat.view(B, H, W, -1).permute(0, 3, 1, 2)  
        climate_feat = F.adaptive_avg_pool2d(climate_feat, output_size=(4, 4))  
                
        Z_sp = torch.cat([Z_sp, climate_feat], dim=1)  
        Z_sp = self.reduce_zsp(Z_sp)  
                
        prestate_18list = [Z_sp]*self.frames

        hidden_states = self.convGRU6(prestate_18list, encode_outputs.pop())
        hidden_states = [self.decode5(h, y[:, t]) for t, h in enumerate(hidden_states)]
    
        hidden_states = self.convGRU6(hidden_states, encode_outputs.pop())
        hidden_states = [self.decode4(h, y[:, t]) for t, h in enumerate(hidden_states)]
        # 3
        hidden_states = self.convGRU6(hidden_states, encode_outputs.pop())
        hidden_states = [self.decode3(h, y[:, t]) for t, h in enumerate(hidden_states)]
        # 4
        hidden_states = self.convGRU5(hidden_states, encode_outputs.pop())
        hidden_states = [self.decode2(h, y[:, t]) for t, h in enumerate(hidden_states)]  
        # 5
        hidden_states = self.convGRU4(hidden_states, encode_outputs.pop())
        hidden_states = [self.decode1(h, y[:, t]) for t, h in enumerate(hidden_states)]
        # 6
        hidden_states = self.convGRU3(hidden_states, encode_outputs.pop())
        hidden_states = [self.decode0(h, y[:, t]) for t, h in enumerate(hidden_states)]
        hidden_states = [self.end(h4) for h4 in hidden_states]
        
        
        return torch.stack(hidden_states,dim=1)



def Generator_full( out_ch: int = 1,frames = 10,device="cuda:0"):
    cfg = {
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "encode": [[7, 20, 32, 64, False, False],      # En1   
                   [6, 64, 32, 128, False, False],    # En2
                   [5, 128, 64, 256, False, False],   # En3
                   [4, 256, 128, 512, False, False],  # En4
                   [4, 512, 256, 512, True, False],   # En5
                    [4,512,256,512,True,True]],   # En6
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 1024, 256, 512, True, True],   # De5
                   [4, 1024, 128, 256, False, True],  # De4
                   [5, 512, 64, 128, False, True],    # De3
                   [6, 256, 32, 64, False, True],     # De2
                   [7, 128, 16, 64, False, True]]     # De1
    }

    return U2Net(cfg, out_ch,device,frames)


