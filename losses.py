
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminatorLoss_hinge(nn.Module):
    """
    Discriminator hinge loss.
    """
    def __init__(self):
        super().__init__()
    def forward(self, T_dis_org,org: bool) :  
        if org is True:
            loss = nn.functional.relu(1 - T_dis_org)
        else:
            loss =nn.functional.relu(1 + T_dis_org)
            
        return torch.mean(loss)

class Generator_loss_skillful(nn.Module):   
    def __init__(
        self,
        w_recon=1.0,
        w_hf=0.04,
        w_gan=0.5,
        eps=0.015,
    ):
        super().__init__()
        self.w_recon = w_recon
        self.w_hf = w_hf
        self.w_gan = w_gan
    @staticmethod
    def gradient_loss(pred, gt):
        # pred, gt: [B,T,1,H,W]
        dx_p = pred[..., :, 1:] - pred[..., :, :-1]
        dx_g = gt  [..., :, 1:] - gt  [..., :, :-1]
        dy_p = pred[..., 1:, :] - pred[..., :-1, :]
        dy_g = gt  [..., 1:, :] - gt  [..., :-1, :]

        return F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g)

    def forward(self, gt, pred, loss_dis):
        L_recon = torch.mean(torch.abs(pred - gt))
        L_hf = self.gradient_loss(pred, gt)
        total = (
            self.w_recon   * L_recon +
            self.w_hf      * L_hf +
            self.w_gan     * loss_dis
        )

        return total
