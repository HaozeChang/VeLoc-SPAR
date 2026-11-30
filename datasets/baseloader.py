import torch
import numpy as np
import MinkowskiEngine as ME    

def mf_collate_fn(batch_list):
    batched_images = []
    batched_poses = []
    batched_masks = []
    all_coords = []
    all_feats = []
    
    for _, sample in enumerate(batch_list):
        batched_images.append(sample['image']) # [T, 5, H, W]
        batched_poses.append(sample['pose'])   # [T + T_vos, 6]
        batched_masks.append(sample['mask'])   # [T, H, W]
        
        for _, (coor, feat) in enumerate(zip(sample['coords'], sample['feats'])):
            if isinstance(coor, np.ndarray):
                coor = torch.from_numpy(coor)
            coor = coor.int()
            if isinstance(feat, np.ndarray):
                feat = torch.from_numpy(feat)
            feat = feat.float()
            all_coords.append(coor)
            all_feats.append(feat)
    out_images = torch.stack(batched_images, dim=0) 
    out_poses = torch.stack(batched_poses, dim=0)   
    out_masks = torch.stack(batched_masks, dim=0)   
    out_coords = ME.utils.batched_coordinates(all_coords)
    out_feats = torch.cat(all_feats, dim=0)

    return {
        "image": out_images,
        "pose": out_poses,
        "mask": out_masks,
        "coords": out_coords,
        "feats": out_feats,
        "batch_size": len(batch_list), 
        "seq_len": sample['image'].shape[0] 
    }
