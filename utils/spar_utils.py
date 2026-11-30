import torch
from torch.nn.utils.rnn import pad_sequence
from collections import OrderedDict
import colorama
from utils.pose_util import qexp_t
from pytorch3d.transforms import quaternion_to_matrix
import os
import math
import numpy as np

def generate_noise(count, min_scale, max_scale, device, B):
    """
    Args:
        count:      int, number of noise samples to generate
        min_scale:  float, minimum scale for the noise
        max_scale:  float, maximum scale for the noise
        device:     torch.device, device on which to generate the noise
        B:          int, batch size
    Returns:
        noise: [B, count, 6] generated noise vectors (translation + rotation)
    """
    scales = torch.rand(B, count, 1, device=device) * (max_scale - min_scale) + min_scale   # random scale [B, count, 1]
    noise_t = torch.randn(B, count, 3, device=device)                                       # generate direction vectors [B, count, 3]
    noise_t[:, :, 2] *= 0.1                                                                 # smaller noise on z-axis
    noise_r = torch.randn(B, count, 3, device=device)
    noise_t = noise_t * scales
    noise_r = noise_r * (scales * 0.25)  # rotation noise usually has a smaller weight # nclt: 0.5 oxford: 0.25
    return torch.cat([noise_t, noise_r], dim=-1)

def load_ckpt(extractor, cfg, accelerator=None):
    """
    Args:
        extractor: nn.Module, the feature extractor model to load the checkpoint into
        cfg: dict, configuration dictionary containing the checkpoint path
        accelerator: optional, accelerator object for distributed training
    Returns:
        extractor: nn.Module, the feature extractor model with the loaded checkpoint    
    """

    ckpt_path = getattr(cfg, "model", {}).get("ckpt", None) or getattr(cfg, "ckpt", None)
    if ckpt_path is None or not os.path.exists(ckpt_path):
        if accelerator is None or accelerator.is_main_process:
            print(colorama.Fore.YELLOW +f"[WARN] ckpt not found or unset: {ckpt_path}"+colorama.Style.RESET_ALL)
            assert ckpt_path is not None and os.path.isfile(ckpt_path), f"ckpt not found or unset: {ckpt_path}"
        return extractor

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    full_state_dict = checkpoint["model"] if (isinstance(checkpoint, dict) and "model" in checkpoint) else checkpoint
    state_dict = OrderedDict()
    prefix = "image_feature_extractor."
    for k, v in full_state_dict.items():
        if k.startswith(prefix):
            state_dict[k[len(prefix):]] = v
    extractor.load_state_dict(state_dict, strict=True)
    print(colorama.Fore.YELLOW +f"loaded: {ckpt_path}"+colorama.Style.RESET_ALL)
    return extractor

def get_curriculum_noise_range(epoch, total_epochs):
    """
    Args:
        epoch: int, current epoch
        total_epochs: int, total number of epochs
    Returns:
        max_noise: float, maximum noise range for the current epoch
        min_noise: float, minimum noise range for the current epoch
    """
    decay_steps = int(0.75 * total_epochs)
    if epoch >= decay_steps:
        p = 1.0
    else:
        p = epoch / decay_steps
    
    start_max = 1.5   
    start_min = 0.5   
    end_max = 0.01    
    end_min = 0.002   
    max_noise = start_max * ((end_max / start_max) ** p)
    min_noise = start_min * ((end_min / start_min) ** p)
    return max_noise,min_noise

def get_proxy_points_from_sparse(sparse_tensor, batch_size, voxel_size): # getting fake pcd from voxel
    """
    Args:
        sparse_tensor: MinkowskiEngine.SparseTensor
        batch_size: int
        voxel_size: float
    Returns:
        padded_points: [B, N_max, 3]
        mask: [B, N_max]
    """
    device = sparse_tensor.device
    coords_list = sparse_tensor.decomposed_coordinates
    proxy_points_list = [c.float().to(device) * voxel_size for c in coords_list]
    padded_points = pad_sequence(proxy_points_list, batch_first=True)
    lengths = torch.tensor([len(p) for p in proxy_points_list], device=device)
    N_max = padded_points.shape[1]
    mask = torch.arange(N_max, device=device).expand(batch_size, N_max) < lengths.unsqueeze(1)
    return padded_points, mask

def pose6d_to_matrix(pose_6d):
    """
    Args:
        pose_6d: [M, 6]
    Returns:
        T: [M, 4, 4]
    """
    device = pose_6d.device
    M = pose_6d.shape[0]
    t = pose_6d[:, :3] # [M, 3]
    # Convert log quaternions on the input device; both functions use (w, x, y, z).
    rot_params = pose_6d[:, 3:].detach().float()  # [M, 3]; preserve detached rotation targets
    R = quaternion_to_matrix(qexp_t(rot_params))  # [M, 3, 3]
    T = torch.eye(4, device=device).unsqueeze(0).repeat(M, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T

def get_distance_batch(scans, poses, voxel_size=0.05):
    """
    Args:
        scans:      MinkowskiEngine.SparseTensor
        poses: [B,6]
        voxel_size: float
    Returns:
        error: [B, B] error[i,j] = distance between pose[i] and pose[j]
    """

    device = scans.device
    B,_ = poses.shape
    proxy_points, valid_mask = get_proxy_points_from_sparse(scans, B, voxel_size)
    N = proxy_points.shape[1]
    pose_mat = pose6d_to_matrix(poses)
    ones = torch.ones(B, N, 1, device=device)
    points_homo = torch.cat([proxy_points, ones], dim=-1).transpose(1, 2)

    # Compute the mean valid-point displacement between each scan's reference pose and every candidate pose.
    anchor_points = points_homo.unsqueeze(1)                                 # Anchor scan points P_i: [B, 1, 4, N]; broadcast over candidate poses j.
    cand_poses = pose_mat.unsqueeze(0)                                       # Candidate poses T_j: [1, B, 4, 4]; broadcast over anchor scans i.
    pred_world = torch.matmul(cand_poses, anchor_points)                     # Broadcast to [B, B, 4, N]; pred_world[i, j] = T_j @ P_i.
    gt_world = torch.bmm(pose_mat, points_homo)                              # Reference world points: [B, 4, N]; gt_world[i] = T_i @ P_i.
    gt_world_expanded = gt_world.unsqueeze(1)                                # [B, 1, 4, N]; broadcast the reference points over candidate poses j.
    
    diff = gt_world_expanded[:, :, :3, :] - pred_world[:, :, :3, :]          # XYZ displacement from the reference: [B, B, 3, N].
    dist_per_point = torch.norm(diff, dim=2)                                 # Euclidean displacement of each point: [B, B, N].
    mask_expanded = valid_mask.unsqueeze(1).expand(B, B, N)                  # [B, B, N]; reuse scan i's valid-point mask for every candidate pose j.
    dist_per_point = dist_per_point * mask_expanded.float()                  # Exclude padded points from the displacement sum.
    valid_count = valid_mask.sum(dim=1).float().clamp(min=1.0).unsqueeze(1)  # Valid points per anchor scan: [B, 1]; clamp to avoid division by zero.
    error = dist_per_point.sum(dim=-1) / valid_count                         # Mean valid-point displacement for each scan-pose pair: [B, B].

    return error


def get_distance_noise(scans, gt_pose, pred_pose, N = 3, voxel_size=0.05):
    """
    Args:
        scans:      MinkowskiEngine.SparseTensor
        gt_pose:    [B, 6]
        pred_pose:  [B, K, 6]
        voxel_size: float
    Returns:
        error: [B, K] K candidate poses in each batch and measures how much distance between each candidate and GT.
        error: [B, K] error[i,j] = distance between pose[i] and pose[j]
    """
    B, K, _ = pred_pose.shape
    device = scans.device

    proxy_points, valid_mask = get_proxy_points_from_sparse(scans, B, voxel_size)
    N = proxy_points.shape[1]    
    gt_pose_expanded = gt_pose.unsqueeze(1).expand(-1, K, -1).reshape(B*K, 6)
    pred_pose_flat = pred_pose.reshape(B*K, 6)
    points_expanded = proxy_points.unsqueeze(1).expand(-1, K, -1, -1).reshape(B*K, N, 3)
    mask_expanded = valid_mask.unsqueeze(1).expand(-1, K, -1).reshape(B*K, N)

    gt_mat = pose6d_to_matrix(gt_pose_expanded)
    cand_mat = pose6d_to_matrix(pred_pose_flat)
    ones = torch.ones(B*K, N, 1, device=device)
    points_homo = torch.cat([points_expanded, ones], dim=-1)
    # [B*K, 4, 4] @ [B*K, 4, N]
    gt_points_world = torch.bmm(gt_mat, points_homo.transpose(1, 2)).transpose(1, 2)
    cand_points_world = torch.bmm(cand_mat, points_homo.transpose(1, 2)).transpose(1, 2)
    dist_per_point = torch.norm(gt_points_world[:, :, :3] - cand_points_world[:, :, :3], dim=-1)

    dist_per_point = dist_per_point * mask_expanded.float()
    valid_count = mask_expanded.sum(dim=1).float().clamp(min=1.0)
    error_flat = dist_per_point.sum(dim=1) / valid_count
    error = error_flat.view(B, K)
    return error


def release_train_dataloader(loader):
    """
    Stop the worker processes of a stage loader that will not be iterated again.

    Both stage loaders are persistent, so the workers of the pretraining stage
    keep living (and holding memory) after the switch to finetuning unless they
    are stopped explicitly. Returns True when workers were actually stopped.

    """
    inner = getattr(loader, "base_dataloader", loader)
    iterator = getattr(inner, "_iterator", None)
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if shutdown is None:
        return False
    shutdown()
    inner._iterator = None
    return True


def resolve_training_config(cfg):
    """Fill optional settings and resolve stage learning rates before training."""
    settings = cfg.train_spar
    for key, default in {
        "weight_decay": 0.01,
        "clip_grad": 1.0,
        "warmup_sche": True,
        "warmup_epochs": 5,
        "warmup_start_factor": 0.2,
        "eta_min": 1e-6,
        "eval_interval": 10,
        "strict_eval": False,
    }.items():
        settings.setdefault(key, default)

    # Per-stage batch sizes: the pretraining stage is lighter than finetuning, so
    # the two may need different values on the same card (e.g. 72 / 64).
    if settings.get("finetune_batch_size") is None:
        settings.finetune_batch_size = settings.batch_size
    for key in ("batch_size", "finetune_batch_size", "val_batch_size"):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"train_spar.{key} must be a positive integer, got {value!r}")

    for key in ("lr_pre", "lr_fine"):
        if settings.get(key) is None:
            settings[key] = settings.get("lr")

    for key in ("lr_pre", "lr_fine", "weight_decay", "clip_grad",
                "warmup_start_factor", "eta_min"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"train_spar.{key} must be a finite number")
        if value < 0 or (key in ("lr_pre", "lr_fine", "warmup_start_factor") and value == 0):
            raise ValueError(f"Invalid train_spar.{key}: {value}")
    if settings.warmup_start_factor > 1:
        raise ValueError("train_spar.warmup_start_factor must be in (0, 1]")
    if settings.eta_min > settings.lr_fine:
        raise ValueError("train_spar.eta_min must not exceed train_spar.lr_fine")
    if not isinstance(settings.warmup_sche, bool):
        raise ValueError("train_spar.warmup_sche must be true or false")
    for key, minimum in (("warmup_epochs", 0), ("eval_interval", 1)):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"train_spar.{key} must be an integer >= {minimum}")
    return cfg


def build_optimizers_and_schedulers(settings, spar, geonet, epochs, model_split):
    import torch.optim as optim
    from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR

    optimizer_pre = optim.AdamW(spar.parameters(), lr=settings.lr_pre,
                               weight_decay=settings.weight_decay)
    optimizer_finetune = optim.AdamW([
        {"params": spar.parameters()},
        {"params": geonet.parameters()},
    ], lr=settings.lr_fine, weight_decay=settings.weight_decay)

    warmup_epochs = settings.warmup_epochs if settings.warmup_sche else 0
    if warmup_epochs > 0:
        scheduler_pre = LinearLR(optimizer_pre, start_factor=settings.warmup_start_factor,
                                 end_factor=1.0, total_iters=warmup_epochs)
    else:
        scheduler_pre = LambdaLR(optimizer_pre, lr_lambda=lambda epoch: 1.0)

    cosine = CosineAnnealingLR(
        optimizer_finetune, T_max=max(1, epochs - model_split - warmup_epochs),
        eta_min=settings.eta_min,
    )
    if warmup_epochs > 0:
        warmup = LinearLR(optimizer_finetune, start_factor=settings.warmup_start_factor,
                          end_factor=1.0, total_iters=warmup_epochs)
        scheduler_finetune = SequentialLR(
            optimizer_finetune, schedulers=[warmup, cosine], milestones=[warmup_epochs],
        )
    else:
        scheduler_finetune = cosine
    return optimizer_pre, optimizer_finetune, scheduler_pre, scheduler_finetune

def should_evaluate(epoch, epochs, interval, dev_run=False):
    """Count completed epochs; always evaluate the final epoch and dev runs."""
    return dev_run or (epoch + 1) % interval == 0 or epoch == epochs - 1

def find_latest_epoch(ckpt_dir):
    """Newest epoch that has both the spar and the geo weights on disk."""
    if not os.path.isdir(ckpt_dir):
        return None
    suffix = "_spar_weights.pth"
    epochs = []
    for entry in os.listdir(ckpt_dir):
        if not entry.endswith(suffix):
            continue
        stem = entry[: -len(suffix)]
        if not stem.isdigit():
            continue
        epoch = int(stem)
        if os.path.exists(os.path.join(ckpt_dir, f"{epoch}_geo_weights.pth")):
            epochs.append(epoch)
    return max(epochs) if epochs else None

def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value

def clip_gradients(accelerator, optimizer, parameters, max_norm):
    """A zero threshold disables clipping; preserve AMP unscaling when enabled."""
    if max_norm > 0:
        import torch

        accelerator.unscale_gradients(optimizer=optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)