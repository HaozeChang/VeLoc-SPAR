import torch
import torch.nn as nn
#from transformers import CLIPModel, AutoProcessor

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='huggingface_hub.*')

    
class ImageEncoderLinear(nn.Module):
    def __init__(self, in_dim=384, proj_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, proj_dim*2),
            nn.GELU(),
            nn.Linear(proj_dim*2, proj_dim)
        )

    def forward(self, x):   # x: [B, in_dim]
        x = self.net(x)
        return x
    
