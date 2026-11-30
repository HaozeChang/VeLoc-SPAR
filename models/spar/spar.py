import os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from .image_encoder import ImageEncoderLinear
from .location_encoder import LocationEncoder
from PIL import Image
from torchvision.transforms import ToPILImage
import pdb

class GatedFusion(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        
        self.fc_img = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU()
        )
        self.fc_geo = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU()
        )
        
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid() 
        )
        
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.constant_(self.gate_net[0].bias, -1.0)

    def forward(self, img_feat, geo_feat):
        h_img = self.fc_img(img_feat)
        h_geo = self.fc_geo(geo_feat)
        
        concat = torch.cat([h_img, h_geo], dim=-1)
        z = self.gate_net(concat) 
        
        fused = z * h_img + (1 - z) * h_geo
        
        out = self.out_proj(fused) + (img_feat + geo_feat) * 0.5
        
        return out

    

class SPAR(nn.Module):
    def __init__(self, queue_size=448):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.image_encoder = ImageEncoderLinear()
        self.location_encoder = LocationEncoder()
        self._initialize_pose_queue(queue_size)
        self.device = "cpu"
        self.image_ln = nn.LayerNorm(512)
        self.sparse_ln = nn.LayerNorm(512) # feature_dim
        self.fuser = GatedFusion(dim=512)

        


    def to(self, device):
        self.device = device
        self.image_encoder.to(device)
        self.location_encoder.to(device)

        self.logit_scale.data = self.logit_scale.data.to(device)
        
        return super().to(device)

    def _initialize_pose_queue(self, queue_size):
        self.queue_size = queue_size
        self.register_buffer("poses_queue", torch.randn(6, self.queue_size))
        self.poses_queue = nn.functional.normalize(self.poses_queue, dim=0)
        self.register_buffer("poses_queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("poses_queue_full", torch.zeros(1, dtype=torch.bool))
    
    @torch.no_grad()
    def dequeue_and_enqueue(self, pose):
        """ Update pose queue

        Args:
            pose (torch.Tensor): Pose tensor of shape (batch_size, 6)
        """
        
        if pose.shape[0] >= self.queue_size:
            self.poses_queue.copy_(pose[-self.queue_size:].t())
            self.poses_queue_ptr.zero_()
            self.poses_queue_full.fill_(True)
            return

        start = int(self.poses_queue_ptr)
        end = start + pose.shape[0]
        tail = min(self.queue_size - start, pose.shape[0])
        self.poses_queue[:, start:start + tail] = pose[:tail].t()
        if end > self.queue_size:
            self.poses_queue[:, :end - self.queue_size] = pose[tail:].t()
        self.poses_queue_ptr[0] = end % self.queue_size
        if end >= self.queue_size:
            self.poses_queue_full[0] = True

    def get_poses_queue(self):
        return self.poses_queue.t()

    def get_valid_poses_queue(self):
        """Return only queue entries written by previous training batches."""
        if bool(self.poses_queue_full.item()):
            return self.get_poses_queue()

        queue_ptr = int(self.poses_queue_ptr.item())
        return self.get_poses_queue()[:queue_ptr]

    def load_state_dict(self, state_dict, strict=True):
        if "poses_queue_full" not in state_dict:
            state_dict = state_dict.copy()
            state_dict["poses_queue_full"] = torch.zeros_like(self.poses_queue_full)
            state_dict["poses_queue_ptr"] = torch.zeros_like(self.poses_queue_ptr)
        return super().load_state_dict(state_dict, strict=strict)
    
    def forward(self, image, location,sparse_feat=None,mode = 'pre'):
        """ forward pass

        Args:
            image (torch.Tensor): Image tensor of shape (n, 3, 224, 224)
            location (torch.Tensor): GPS location tensor of shape (m, 2)

        Returns:
            logits_per_image (torch.Tensor): Logits per image of shape (n, m)
        """

        # Compute Features
        
        image_features = self.image_encoder(image)
        image_features = self.image_ln(image_features)
        if sparse_feat is not None:
            sparse_feat = self.sparse_ln(sparse_feat)
            image_features = self.fuser(image_features, sparse_feat)
        location_features = self.location_encoder(location,mode)
        logit_scale = self.logit_scale.exp()
        
        # Normalize features
        image_features = F.normalize(image_features, dim=1)
        location_features = F.normalize(location_features, dim=1)
        
        # Cosine similarity (Image Features & Location Features)
        logits_per_image = logit_scale * (image_features @ location_features.t())

        return logits_per_image

    @torch.no_grad()
    def predict(self, image_path, top_k):
        """ Given an image, predict the top k GPS coordinates

        Args:
            image_path (str): Path to the image
            top_k (int): Number of top predictions to return

        Returns:
            top_pred_gps (torch.Tensor): Top k GPS coordinates of shape (k, 2)
            top_pred_prob (torch.Tensor): Top k GPS probabilities of shape (k,)
        """
        image = Image.open(image_path)
        image = self.image_encoder.preprocess_image(image)
        image = image.to(self.device)

        gps_gallery = self.gps_gallery.to(self.device)

        logits_per_image = self.forward(image, gps_gallery)
        probs_per_image = logits_per_image.softmax(dim=-1).cpu()

        # Get top k predictions
        top_pred = torch.topk(probs_per_image, top_k, dim=1)
        top_pred_gps = self.gps_gallery[top_pred.indices[0]]
        top_pred_prob = top_pred.values[0]

        return top_pred_gps, top_pred_prob