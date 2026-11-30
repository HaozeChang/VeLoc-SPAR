import torch
import torch.nn.functional as F
from utils.spar_utils import get_distance_batch

def finetune_ranking_loss(pred_scores, gt_errors):
    """
    Args:
        pred_scores: [B, K] Index 0 = GT
        gt_errors:   [B, K] Index 0 = GT (error should be close to 0)
    Returns:
        loss: scalar
    """
    neg_scores = pred_scores[:, 1:]                 # [B, K-1]
    neg_errors = gt_errors[:, 1:]                   # [B, K-1]
    score_diff = neg_scores.unsqueeze(2) - neg_scores.unsqueeze(1)
    error_diff = neg_errors.unsqueeze(2) - neg_errors.unsqueeze(1)
    target = (error_diff < 0).float()
    mask = (torch.abs(error_diff) > 0.05).float() 
    loss_matrix = F.binary_cross_entropy_with_logits(score_diff, target, reduction='none')
    masked_loss = loss_matrix * mask 
    loss = masked_loss.sum() / (mask.sum() + 1e-8)
    return loss

def clip_like_loss(logits: torch.Tensor,criterion,device,symmetric: bool = False):
    """
    Args:
        logits: [M, M] similarity matrix (image → pose)
        criterion: loss function to use for computing the loss
        device: torch.device, device to place the labels on
        symmetric: if True, use both directions (i2p + p2i) / 2
    Returns:
        loss: scalar
    """
    M = logits.size(0)
    labels = torch.arange(M, device=device)
    loss_i2p = criterion(logits, labels)
    if not symmetric:
        return loss_i2p
    logits_p2i = logits.t().contiguous()
    loss_p2i = criterion(logits_p2i, labels)
    return 0.5 * (loss_i2p + loss_p2i)

def batch_wise_ranking_loss_negatives_only(scans, pose, scores, voxel_size, sigma=3.0):
    """
    Args:
        scans:      MinkowskiEngine.SparseTensor
        pose:       [B, 6]
        scores:     [B, B] predicted similarity scores
        voxel_size: float
        sigma:      float, Gaussian kernel width for target similarity
    Returns:
        loss: scalar
    """
    B = pose.shape[0]
    pred_scores = scores[:, :B] # [B, B]
    with torch.no_grad():
        phys_dist = get_distance_batch(scans, pose,voxel_size)
        target_sim = torch.exp(-(phys_dist**2) / (2 * sigma**2))
    mask = ~torch.eye(B, dtype=torch.bool, device=scores.device)

    pred_neg = pred_scores[mask].view(B, B-1)
    target_neg = target_sim[mask].view(B, B-1)
    pred_mean = pred_neg.mean(dim=1, keepdim=True)
    pred_std = pred_neg.std(dim=1, keepdim=True) + 1e-8
    pred_norm = (pred_neg - pred_mean) / pred_std
    target_mean = target_neg.mean(dim=1, keepdim=True)
    target_std = target_neg.std(dim=1, keepdim=True) + 1e-8
    target_norm = (target_neg - target_mean) / target_std
    
    # Compute correlation coefficient
    correlation = (pred_norm * target_norm).mean(dim=1) 
    loss = 1.0 - correlation.mean()# Loss
    return loss