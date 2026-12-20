# -*- coding: utf-8 -*-
import argparse
import gc
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from Discriminator import Spatial, Temporal, PatchDiscriminatorSeq
from LandcoverEmbedding import LandcoverEmbedding
from VegeGAN import Generator_full
from climate_tem_cross import TEM_Cross_Attn
from losses import Generator_loss_skillful, DiscriminatorLoss_hinge
from lr_scheduler import LambdaLinearScheduler
from utils import rainprint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_output_dirs(args):
    os.makedirs(args.image_save_dir, exist_ok=True)
    for name in ("gen", "temporal_dis", "spatial_dis", "patch_dis", "tem_cross", "land"):
        os.makedirs(os.path.join(args.save_root, name), exist_ok=True)


def squeeze_single_channel(sequence, name):
    if sequence.ndim == 5 and sequence.shape[2] == 1:
        return sequence.squeeze(2)
    if sequence.ndim == 4:
        return sequence
    raise ValueError(f"{name} must have shape [B, T, 1, H, W] or [B, T, H, W].")


def expand_history_mask(history, target_frames):
    mask = (history != 0).float()
    repeat_factor = (target_frames + mask.shape[1] - 1) // mask.shape[1]
    return mask.repeat(1, repeat_factor, 1, 1, 1)[:, :target_frames]


class MyDataset(Dataset):
    """Load NDVI, climate-driver, and land-cover samples."""
    def __init__(self, ndvi_path, climate_path, landcover_path, id_csv_path, Normalized=False):
        super(MyDataset, self).__init__()
        self.ndvi_root = ndvi_path
        self.climate_root = climate_path
        self.landcover_root = landcover_path
        self.Normalized = Normalized
        self.filenames = sorted(os.listdir(ndvi_path)) 

        df = pd.read_csv(id_csv_path)
        train_ids = df['train'].dropna().astype(int).tolist()

        self.filenames = []
        for tid in train_ids:
            fname = f"{tid:07d}.npy"   
            if os.path.exists(os.path.join(ndvi_path, fname)):
                self.filenames.append(fname)
            else:
                print(f"Warning: file {fname} does not exist and will be skipped.")
      
    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):   
        fname = self.filenames[index]  

        ndvi_path = os.path.join(self.ndvi_root, fname)
        ndvi = np.load(ndvi_path)
        ndvi = torch.from_numpy(ndvi).float()  
        
        y1 = ndvi[:10]  
        x = ndvi[10:15] 
        y2 = ndvi[15:25] 
            
        climate_path = os.path.join(self.climate_root, fname)
        climate = np.load(climate_path)
        climate = torch.from_numpy(climate).float()
            
        y1_climate = climate[:, 0:160]     
        x_climate  = climate[:, 160:240]   
        y2_climate = climate[:, 240:400]   
            
        landcover_path = os.path.join(self.landcover_root, fname)
        landcover = np.load(landcover_path)
        landcover = torch.from_numpy(landcover).long()
        if landcover.dim() == 2:
            landcover = landcover.unsqueeze(0)  
        if self.Normalized:
            ndvi = torch.clip(ndvi, 0, 1)
            climate = torch.clip(climate, 0, 1)

        return y1, x, y2, y1_climate,x_climate,y2_climate, landcover



def train(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA is not available. Training on CPU is not supported."
    set_seed(args.seed)
    ensure_output_dirs(args)
    print("##### Build The train #######")
    write = SummaryWriter(log_dir=args.log_dir)
    
    Generate_net = Generator_full(frames=10, device=str(device)).to(device)
    sum_Generate_net = sum(p.numel() for p in Generate_net.parameters())* 4 / (1024 ** 2)
    print("Generate_net total number of parameters is {}MB".format(round(sum_Generate_net,2 )))
    
    Spatial_dis = Spatial().to(device)
    Temporal_dis = Temporal().to(device)
    Patch_dis = PatchDiscriminatorSeq().to(device)
    lc_embed = LandcoverEmbedding(num_classes=17, emb_dim=10).to(device)
    tem_cross = TEM_Cross_Attn().to(device)

    
    start_epoch = 0
    
    
    Spatial_dis_sum = sum(p.numel() for p in Spatial_dis.parameters())* 4 / (1024 ** 2)
    
    Temporal_dis_sum = sum(p.numel() for p in Temporal_dis.parameters())* 4 / (1024 ** 2)
    
    Patch_dis_sum = sum(p.numel() for p in Patch_dis.parameters())* 4 / (1024 ** 2)


    
    
    cycle_lengths=[100000000000000]
    f_start = [1e-6]
    f_max = [1.]
    f_min = [1.]
    warm_up_steps = [1000]
    
    # Jointly optimize the generator backbone, land-cover embedding, and TEM.
    Generate_net_optim = optim.Adam(list(Generate_net.parameters()) + list(lc_embed.parameters()) + list(tem_cross.parameters()),lr=args.lr_gen, betas=(0, 0.999))


    Spatial_dis_optim = optim.Adam(Spatial_dis.parameters(),lr=args.lr_dis,betas=(0,0.999))
    
    Temporal_dis_optim = optim.Adam(Temporal_dis.parameters(),lr=args.lr_dis,betas=(0,0.999))
    
    Patch_dis_optim = optim.Adam(Patch_dis.parameters(),lr=args.lr_dis,betas=(0,0.999))
    
    
    scheduler_Gen = lr_scheduler.LambdaLR(Generate_net_optim, lr_lambda=LambdaLinearScheduler(warm_up_steps=warm_up_steps, f_max=f_max, f_min=f_min, f_start=f_start,
                                                                                           cycle_lengths=cycle_lengths).schedule)
    
    scheduler_Spa = lr_scheduler.LambdaLR(Spatial_dis_optim, lr_lambda=LambdaLinearScheduler(warm_up_steps=warm_up_steps, f_max=f_max, f_min=f_min, f_start=f_start,
                                                                                           cycle_lengths=cycle_lengths).schedule)
    
    scheduler_Tem = lr_scheduler.LambdaLR(Temporal_dis_optim, lr_lambda=LambdaLinearScheduler(warm_up_steps=warm_up_steps, f_max=f_max, f_min=f_min, f_start=f_start,
                                                                                           cycle_lengths=cycle_lengths).schedule)
    
    scheduler_Pat = lr_scheduler.LambdaLR(Patch_dis_optim, lr_lambda=LambdaLinearScheduler(warm_up_steps=warm_up_steps, f_max=f_max, f_min=f_min, f_start=f_start,
                                                                                           cycle_lengths=cycle_lengths).schedule)
                                                                                            
    
    print("Spatial_dis_sum total number of parameters is {}MB \nTemporal_dis_sum total number of parameters is {}MB \nPatch_dis_sum total number of parameters is {}MB".format(round(Spatial_dis_sum,2),round(Temporal_dis_sum,2),round(Patch_dis_sum,2)))
    print("ready dataset")
    
  
    mydataset = MyDataset(
        ndvi_path=os.path.join(args.data_root, "ndvi"),
        climate_path=os.path.join(args.data_root, "climate"),
        landcover_path=os.path.join(args.data_root, "landcover"),
        id_csv_path=args.id_csv 
    )
    dataloader = DataLoader(
        mydataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    
    # choose generator funciton
    Generator_loss_skillful_f = Generator_loss_skillful(
        w_recon=args.w_recon,
        w_hf=args.w_hf,
        w_gan=args.w_gan,
    ).to(device)
    DiscriminatorLoss_hinge_f = DiscriminatorLoss_hinge().to(device)    
    global_step = 0
    
    for epoch in range(start_epoch + 1, args.num_epochs + 1):
        print(f"epoch: {epoch}")
        for step,dataes in enumerate(tqdm(dataloader)):
            global_step += 1
            ### Training the Generate #####
            # x,y,climate,landcover = dataes
            y1, x, y2, y1_climate,x_climate,y2_climate, landcover=dataes
            #
            y1=y1.to(device).float()
            x=x.to(device).float()
            y2=y2.to(device).float()
            
            y1_climate=y1_climate.to(device).float()
            x_climate=x_climate.to(device).float()
            y2_climate=y2_climate.to(device).float()
            
            landcover=landcover.to(device).long()

            prior_ndvi = squeeze_single_channel(y1, "y1")
            historical_ndvi = squeeze_single_channel(x, "x")
            variable = tem_cross(prior_ndvi, y2_climate)

            if variable.ndim == 4:    
                variable = variable.unsqueeze(2) 

            last_frame = x[:, -1, :, :, :] 
            outputs = []
            running_sum = last_frame
            for t in range(variable.shape[1]):  
                 running_sum = running_sum + variable[:, t, :, :, :]
                 outputs.append(running_sum)
            result = torch.stack(outputs, dim=1)

            new_result = lc_embed(landcover, timesteps=y2.shape[1], ndvi_init=result)

            Generate_net.train()
            gen_out = Generate_net(historical_ndvi, x_climate, new_result)

            # Train generator.
            gen_out_detached = gen_out.detach()
            future_mask = expand_history_mask(x, gen_out.shape[1])
            temporal_mask = expand_history_mask(x, x.shape[1] + gen_out.shape[1])

            tem_input_fake = torch.cat([x, gen_out], dim=1) * temporal_mask
            tem_out = Temporal_dis(tem_input_fake)
            spa_loss = Spatial_dis(gen_out * future_mask)
            patch_out = Patch_dis(gen_out * future_mask)
            
            dis_loss = DiscriminatorLoss_hinge_f(spa_loss,True)+DiscriminatorLoss_hinge_f(tem_out,True)+DiscriminatorLoss_hinge_f(patch_out,True)

            Gen_loss = Generator_loss_skillful_f(y2,gen_out,dis_loss)

            Generate_net_optim.zero_grad()

            Gen_loss.backward()
            
            Generate_net_optim.step()
            
            write.add_scalar("Generate loss", Gen_loss.item(), global_step)
            
            ### Train the discriminators
            """
            Train the spatial discriminator.
            """
            Spatial_dis_optim.zero_grad()
            s_mask = future_mask
            s_mask_gen_out = gen_out_detached * s_mask
            s_mask_y = y2 * s_mask
            spa_loss_fake = Spatial_dis(s_mask_gen_out.detach())  
            spa_loss_real = Spatial_dis(s_mask_y)

            spa_loss_traing = DiscriminatorLoss_hinge_f(spa_loss_fake,False)+DiscriminatorLoss_hinge_f(spa_loss_real,True)
            spa_loss_traing.backward()
            Spatial_dis_optim.step()
            
            write.add_scalar("Spatial loss", spa_loss_traing.item(), global_step)
            
            """
            Train the temporal discriminator.
            """
            Temporal_dis_optim.zero_grad()
            t_mask = temporal_mask
            t_mask_tem = torch.cat([x, gen_out_detached],dim=1) * t_mask
            tem_loss_fake = Temporal_dis(t_mask_tem)  
            t_mask_input = torch.cat([x,y2],dim=1) * t_mask
            tem_loss_real = Temporal_dis(t_mask_input)

            Tem_loss_traing = DiscriminatorLoss_hinge_f(tem_loss_fake,False)+DiscriminatorLoss_hinge_f(tem_loss_real,True)
            Tem_loss_traing.backward()
            Temporal_dis_optim.step()
            
            """
            Train the patch discriminator.
            """
            Patch_dis_optim.zero_grad()
            p_mask = future_mask
            p_mask_gen_out = gen_out_detached * p_mask
            p_mask_y = y2 * p_mask
            pat_loss_fake = Patch_dis(p_mask_gen_out.detach())  
            pat_loss_real = Patch_dis(p_mask_y)

            pat_loss_traing = DiscriminatorLoss_hinge_f(pat_loss_fake,False)+DiscriminatorLoss_hinge_f(pat_loss_real,True)
            pat_loss_traing.backward()
            Patch_dis_optim.step()
            
            write.add_scalar("Temporal loss", Tem_loss_traing.item(), global_step)
            write.add_scalar("Patch loss", pat_loss_traing.item(), global_step)
            write.add_scalar("Gen_lr", Generate_net_optim.param_groups[0]['lr'], global_step)
            write.add_scalar("Spa_lr", Spatial_dis_optim.param_groups[0]['lr'], global_step)
            write.add_scalar("Tem_lr", Temporal_dis_optim.param_groups[0]['lr'], global_step)
            write.add_scalar("Patch_lr", Patch_dis_optim.param_groups[0]['lr'], global_step)
            scheduler_Gen.step()
            scheduler_Spa.step()
            scheduler_Tem.step()
            scheduler_Pat.step()
            
            write.flush()

 
            if epoch % 10 == 0:

                mask = (x == 0)  
                gen_out_vis = gen_out_detached.clone()
                mask_expanded = torch.zeros_like(gen_out_vis, dtype=torch.bool) 
                T_in = x.shape[1]
                T_out = gen_out_vis.shape[1]
                B = x.shape[0]

                for batch_idx in range(B):
                    for x_group_idx in range(T_in):
                        y_start = (x_group_idx * T_out) // T_in
                        y_end = ((x_group_idx + 1) * T_out) // T_in
                        
                        mask_expanded[batch_idx, y_start:y_end] = mask[batch_idx, x_group_idx].unsqueeze(0)

                gen_out_vis[mask_expanded] = 0

                out = torch.concat([x, gen_out_vis],dim=1)
                out[out == 0] = np.nan  

                rainprint(out, os.path.join(args.image_save_dir, f"{epoch}.jpg"))
                torch.save(Generate_net.state_dict(), os.path.join(args.save_root, "gen", f"gen-{epoch}.pth"))
                torch.save(Temporal_dis.state_dict(), os.path.join(args.save_root, "temporal_dis", f"temporal-dis-{epoch}.pth"))
                torch.save(Spatial_dis.state_dict(), os.path.join(args.save_root, "spatial_dis", f"spatial-dis-{epoch}.pth"))
                torch.save(Patch_dis.state_dict(), os.path.join(args.save_root, "patch_dis", f"patch-dis-{epoch}.pth"))
                torch.save(tem_cross.state_dict(), os.path.join(args.save_root, "tem_cross", f"tem-cross-{epoch}.pth"))
                torch.save(lc_embed.state_dict(), os.path.join(args.save_root, "land", f"land-{epoch}.pth"))
                
                
    write.close()        
    torch.cuda.empty_cache()
    gc.collect()
       


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_root', type=str, default='')
    parser.add_argument('--id_csv', type=str, default='')
    
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_epochs', type=int, default=120)
    parser.add_argument('--lr_gen', type=float, default=1e-3)
    parser.add_argument('--lr_dis', type=float, default=1e-3)
    parser.add_argument('--w_recon', type=float, default=1.0)
    parser.add_argument('--w_gan',   type=float, default=0.5)
    parser.add_argument('--w_hf', type=float, default=0.04)
    parser.add_argument('--save_root', type=str, default="outputs/checkpoints")
    parser.add_argument('--image_save_dir', type=str, default="outputs/images")
    parser.add_argument('--log_dir', type=str, default="runs/vegegan")
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', type=str, default="cuda:0")

    args = parser.parse_args()
    train(args)
