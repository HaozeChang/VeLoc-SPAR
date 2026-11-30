import torch
import torch.nn as nn
import MinkowskiEngine as ME

# =========================================================================
#  infra : layernorm fails under FP16
# =========================================================================

class SafeMinkowskiLayerNorm(nn.Module):
    """
    handmade Minkowski LayerNorm including FP32 transform

    """
    def __init__(self, num_features):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)

    def forward(self, x: ME.SparseTensor):
        feats = x.F
        
        if feats.dtype == torch.float16:
            feats_fp32 = feats.float()
            out_feats_fp32 = self.norm(feats_fp32)
            out_feats = out_feats_fp32.half()
        else:
            out_feats = self.norm(feats)
            
        out = ME.SparseTensor(
            features=out_feats,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
            tensor_stride=x.tensor_stride
        )
        return out

class SafeMinkowskiMaxPooling(nn.Module):
    """Apply sparse global max pooling in FP32 for low-precision inputs."""

    def __init__(self):
        super().__init__()
        self.pool = ME.MinkowskiGlobalMaxPooling()

    def forward(self, x: ME.SparseTensor):
        original_dtype = x.F.dtype
        promote = original_dtype in (torch.float16, torch.bfloat16)

        if promote:
            x = ME.SparseTensor(
                features=x.F.float(),
                coordinate_map_key=x.coordinate_map_key,
                coordinate_manager=x.coordinate_manager,
            )

        pooled = self.pool(x)
        if not promote:
            return pooled

        # Global pooling creates a new coordinate map; preserve the pooled map.
        return ME.SparseTensor(
            features=pooled.F.to(original_dtype),
            coordinate_map_key=pooled.coordinate_map_key,
            coordinate_manager=pooled.coordinate_manager,
        )


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dimension=3):
        super(BasicBlock, self).__init__()
        
        self.conv1 = ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=3, stride=stride, dimension=dimension)
        self.norm1 = SafeMinkowskiLayerNorm(out_channels)
        self.relu = ME.MinkowskiReLU(inplace=True)
        
        self.conv2 = ME.MinkowskiConvolution(out_channels, out_channels, kernel_size=3, stride=1, dimension=dimension)
        self.norm2 = SafeMinkowskiLayerNorm(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=1, stride=stride, dimension=dimension),
                SafeMinkowskiLayerNorm(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        return self.relu(out)


class CoordAwarePooling(nn.Module):
    def __init__(self, in_channels, out_channels, scene_radius=50.0, voxel_size=0.05):
        super().__init__()
        self.scene_radius = scene_radius
        self.voxel_size = voxel_size
        
        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 3, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        
        self.pool = SafeMinkowskiMaxPooling()

    def forward(self, x: ME.SparseTensor):
        feats = x.F # [N, C]
        
        coords = x.C[:, 1:].float() * self.voxel_size 
        norm_coords = coords / self.scene_radius
        
        # [N, C] + [N, 3] -> [N, C+3]
        if feats.dtype == torch.float16:
            norm_coords = norm_coords.half()
            
        cat_feat = torch.cat([feats, norm_coords], dim=1)
        
        spatial_feat = self.mlp(cat_feat)
        out_sparse = ME.SparseTensor(
            features=spatial_feat,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
            tensor_stride=x.tensor_stride
        )
        
        # 6. Global Max Pooling -> [Batch, out_channels]
        return self.pool(out_sparse).F

class FineGrainedMinkUNet(ME.MinkowskiNetwork):
    def __init__(self, in_channels=4, out_channels=512, dimension=3, voxel_size=0.05):
        super(FineGrainedMinkUNet, self).__init__(dimension)
        self.voxel_size = voxel_size
        
        # Stride: 1 -> 2 -> 4 -> 8
        CH = [32, 64, 128, 256] 
        
        # --- Encoder ---
        self.stem = nn.Sequential(
            ME.MinkowskiConvolution(in_channels, CH[0], kernel_size=3, stride=2, dimension=dimension),
            SafeMinkowskiLayerNorm(CH[0]),
            ME.MinkowskiReLU(inplace=True)
        )
        
        self.enc1 = self._make_layer(BasicBlock, CH[0], CH[0], blocks=1, stride=1)
        self.enc2 = self._make_layer(BasicBlock, CH[0], CH[1], blocks=1, stride=2) # Down 4x total
        self.enc3 = self._make_layer(BasicBlock, CH[1], CH[2], blocks=1, stride=2) # Down 8x total
        self.enc4 = self._make_layer(BasicBlock, CH[2], CH[3], blocks=1, stride=2) # Down 16x (Global Context)
        
        # --- Decoder Deconv---
        self.up3 = ME.MinkowskiConvolutionTranspose(CH[3], CH[2], kernel_size=2, stride=2, dimension=dimension)
        self.dec3 = self._make_layer(BasicBlock, CH[2], CH[2], blocks=1, stride=1)
        
        self.up2 = ME.MinkowskiConvolutionTranspose(CH[2], CH[1], kernel_size=2, stride=2, dimension=dimension)
        self.dec2 = self._make_layer(BasicBlock, CH[1], CH[1], blocks=1, stride=1)
        
        self.up1 = ME.MinkowskiConvolutionTranspose(CH[1], CH[0], kernel_size=2, stride=2, dimension=dimension)
        self.dec1 = self._make_layer(BasicBlock, CH[0], CH[0], blocks=1, stride=1)
        
        # --- Final Output ---
        self.final_proj = ME.MinkowskiConvolution(CH[0], 256, kernel_size=1, stride=1, dimension=dimension)
        
        # head
        self.pooling_head = CoordAwarePooling(in_channels=256, out_channels=out_channels, 
                                            scene_radius=50.0, voxel_size=self.voxel_size)

    def _make_layer(self, block, in_c, out_c, blocks, stride):
        layers = []
        layers.append(block(in_c, out_c, stride=stride))
        for _ in range(1, blocks):
            layers.append(block(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # --- Encoder ---
        x0 = self.stem(x)   # [N, 32], Stride 2
        x1 = self.enc1(x0)  # [N, 32], Stride 2
        x2 = self.enc2(x1)  # [N/8, 64], Stride 4
        x3 = self.enc3(x2)  # [N/64, 128], Stride 8
        x4 = self.enc4(x3)  # [N/512, 256], Stride 16 (Global Context)
        
        # --- Decoder (U-Net Style) ---
        # 1. Up to Stride 8
        u3 = self.up3(x4)   
        x3_out = self.dec3(u3 + x3) 
        
        # 2. Up to Stride 4
        u2 = self.up2(x3_out)
        x2_out = self.dec2(u2 + x2)
        
        # 3. Up to Stride 2 (High Res Geometry)
        u1 = self.up1(x2_out)
        x1_out = self.dec1(u1 + x1)
        
        # --- Output Head ---
        out_feat = self.final_proj(x1_out)
        global_descriptor = self.pooling_head(out_feat)
        return global_descriptor
