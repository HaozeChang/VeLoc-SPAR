import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.rff import GaussianEncoding
import pdb

class LocationEncoderCapsule(nn.Module):
    def __init__(self, sigma):
        super(LocationEncoderCapsule, self).__init__()
        rff_encoding = GaussianEncoding(sigma=sigma, input_size=6, encoded_size=256)
        self.km = sigma
        self.capsule = nn.Sequential(rff_encoding,
                                        nn.Linear(512, 1024),
                                        nn.ReLU(),
                                        nn.Linear(1024, 1024),
                                        nn.ReLU(),
                                        nn.Linear(1024, 1024),
                                        nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024, 512))

    def forward(self, x):
        x = self.capsule(x)
        x = self.head(x)
        return x


class LocationEncoder(nn.Module):
    def __init__(self, sigma=[2**0, 2**1, 2**2, 2**4, 2**8, 2**10]):
        super(LocationEncoder, self).__init__()
        self.sigma = sigma
        self.n = len(self.sigma)

        self.capsules = nn.ModuleList([
            LocationEncoderCapsule(sigma=s) for s in self.sigma
        ])

        self.raw_encoder = nn.Sequential(
            nn.Linear(6, 512),
            nn.LayerNorm(512),
            nn.ReLU()
        )
        
        total_input_dim = 512 * (self.n + 1)
        
        self.fusion = nn.Sequential(
            nn.Linear(total_input_dim, 1024), 
            nn.LayerNorm(1024),              
            nn.ReLU(),
            nn.Linear(1024, 512)              
        )

    def forward(self, location,mode):
        features = []
        feat_raw = self.raw_encoder(location)
        features.append(feat_raw)

        for i, capsule in enumerate(self.capsules):
            out = capsule(location)
            features.append(out)
        combined = torch.cat(features, dim=-1) # [B, total_dim]
        out = self.fusion(combined)
        return out