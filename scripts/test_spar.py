import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Keep BLAS thread pools small (one dataloader worker per 48-core box cost too
# much in training) and never open a GUI backend for the saved plots.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

from accelerate import Accelerator
from hydra.utils import instantiate
from omegaconf import OmegaConf
import os
import torch
import torch.nn.functional as F

from utils.pose_stats import get_pose_stats_path
from utils.utils import seed_all_random_engines
from utils.pose_util import val_translation
import MinkowskiEngine as ME #os.environ.setdefault("OMP_NUM_THREADS", "12")

from datasets.composition import MF
from datasets.baseloader import mf_collate_fn

from models.spar.spar import SPAR
from models.spar.geonet import FineGrainedMinkUNet

from tqdm import tqdm
import os
import numpy as np
import colorama
import matplotlib.pyplot as plt
import seaborn as sns
from utils.spar_utils import load_ckpt, get_distance_batch
from utils.spar_utils import resolve_training_config, _jsonable, find_latest_epoch
from scipy.stats import pearsonr, spearmanr


@torch.no_grad()
def test_score_distance_correlation(model, test_loader,
                                    device, name, dir_name, voxel_size=0.05, plot=True):
    
    spar, rangeimg_extractor, geonet = model
    spar.eval()
    rangeimg_extractor.eval()
    geonet.eval()
    
    all_scores = []
    all_dists = []
    
    print(">>> starting validating score-distance correlation...")

    for _, batch in enumerate(tqdm(test_loader, total=len(test_loader), ncols=85, position=1)):
        images = batch["image"].to(device, non_blocking=True)                   # [B, N, 5, 32, 512]
        poses  = batch["pose"].to(device, non_blocking=True)                    # [B, N, 6]
        input_sparse = ME.SparseTensor(
            features=batch['feats'].to(device).float(),
            coordinates=batch['coords'].to(device))
        B, N = images.shape[:2]
        query_images = images[:, -1]                                            # [B, 5, 32, 512]
        gt_poses     = poses[:, -1]                                             # [B, 6] 

        query_feat, _ = rangeimg_extractor(query_images)
        output_sparse = geonet(input_sparse)
        output_dense = output_sparse.reshape(B, N, -1)                          # [B, N, C]

        target_feat = output_dense[:, -1, :]                                    # [B, C]
        raw_coords = input_sparse.C
        spatial_feat = input_sparse.F
        total_old_batches = raw_coords[:, 0].max().item() + 1
        target_flat_indices = torch.arange(B, device=device) * N + (N - 1)
        map_tensor = torch.full((total_old_batches + 1,), -1, dtype=torch.long, device=device)
        map_tensor[target_flat_indices] = torch.arange(B, device=device)        
        point_old_indices = raw_coords[:, 0].long()
        point_new_batch_ids = map_tensor[point_old_indices]
        mask = point_new_batch_ids >= 0

        final_feats = spatial_feat[mask]
        final_coords = raw_coords[mask].clone()
        final_coords[:, 0] = point_new_batch_ids[mask]
        scans = ME.SparseTensor(
            features=final_feats, coordinates=final_coords,
            tensor_stride=input_sparse.tensor_stride, device=device)
        
        scores = spar(query_feat, gt_poses, target_feat)                        # [B, B]
        dists = get_distance_batch(scans, gt_poses, voxel_size=voxel_size)      # [B, B]

        scores_np = scores.detach().cpu().numpy()
        dists_np = dists.detach().cpu().numpy()
        all_scores.append(scores_np.flatten())
        all_dists.append(dists_np.flatten())
        
    full_scores = np.concatenate(all_scores)
    full_dists = np.concatenate(all_dists)

    valid_mask = np.isfinite(full_scores) & np.isfinite(full_dists)
    if not valid_mask.any():
        print("Error: All scores/dists are invalid (NaN/Inf)!")
        return {"pearson": float("nan"), "spearman": float("nan")}
    
    full_scores = full_scores[valid_mask]
    full_dists = full_dists[valid_mask]

    total_p_corr, _ = pearsonr(full_scores, full_dists)
    total_s_corr, _ = spearmanr(full_scores, full_dists)

    print(f"\n=== RESULTS ===")
    print(f" =========   Pearson Correlation  =========: {total_p_corr:.4f}")
    print(f" =========   Spearman Correlation  ========: {total_s_corr:.4f}")
    
    if total_p_corr < -0.5:
        print("✅ Success: Strong negative correlation.")
    elif total_p_corr > 0.5:
        print("❌ Warning: Strong positive correlation.")
    else:
        print("⚠️ Warning: Correlation is very weak.")

    if plot and len(all_scores) > 0:
        flat_scores = full_scores
        flat_dists = full_dists
        if len(flat_scores) > 5000:
            indices = np.random.choice(len(flat_scores), size=5000, replace=False)
            plot_scores = flat_scores[indices]
            plot_dists = flat_dists[indices]
        else:
            plot_scores = flat_scores
            plot_dists = flat_dists
        sns.set_theme(style="darkgrid")
        g = sns.jointplot(x=plot_dists, y=plot_scores, kind="reg", truncate=False,
                color="#4C72B0",
                scatter_kws={'alpha': 0.3, 's': 15, 'linewidths': 0}, 
                line_kws={'color': '#C44E52', 'linewidth': 2}
                )
        g.set_axis_labels("Physical Distance Error (m)", "Critic Predicted Score", fontsize=12)
        plt.savefig(os.path.join(dir_name,str(name)+".png"), dpi=300, bbox_inches='tight')
        plt.close()
        sns.reset_defaults() 
        print(f"Seaborn visualization saved")

    return {"pearson": float(total_p_corr), "spearman": float(total_s_corr)}


@torch.no_grad()
def test_local(test_loader, model, accelerator, training_mode, seed):

    spar, rangeimg_extractor, geonet = model
    device = next(spar.parameters()).device
    
    M = 20                                                      #1 GT + 19 Negatives
    noise_t_std = 0.05
    noise_r_std = 0.02
    
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    
    all_ranks = [] 
    all_pos_scores  = [] # GT scores
    all_neg_scores  = [] # Negative scores
    all_plot_scores = [] # flatten
    all_plot_dists  = [] # flattened error

    for _, batch in enumerate(tqdm(test_loader, total=len(test_loader), ncols=85, position=1)):
        images = batch["image"].to(device, non_blocking=True)
        poses  = batch["pose"].to(device, non_blocking=True)
        input_sparse = ME.SparseTensor(
            features=batch['feats'].to(device).float(),
            coordinates=batch['coords'].to(device))
        B, N = images.shape[:2]
        query_images = images[:, -1]                            # [B, 5, 32, 512]
        gt_poses     = poses[:, -1]                             # [B, 6]
        
        noise_t = torch.randn(B, M-1, 3, device=device, generator=generator) * noise_t_std
        noise_t[:, :, 2] *= 0.1
        noise_r = torch.randn(B, M-1, 3, device=device, generator=generator) * noise_r_std

        # Compute physical distance (for correlation plotting)
        # The distance of GT is 0; the distance of Negatives is the norm/magnitude of noise_t
        # shape: [B, M-1]
        dist_errs   = torch.norm(noise_t, dim=-1)
        noise       = torch.cat([noise_t, noise_r], dim=-1)                       # [B, M-1, 6]
        gt_expanded = gt_poses.unsqueeze(1).expand(-1, M-1, -1)                   # [B, M-1, 6]
        noisy_poses = gt_expanded + noise                                         # [B, M-1, 6]
        candidate_poses = torch.cat([gt_poses.unsqueeze(1), noisy_poses], dim=1)  # [B, M, 6]
        
        query_feat, _ = rangeimg_extractor(query_images)
        query_feat = spar.image_encoder(query_feat)
        query_feat = spar.image_ln(query_feat)
        if training_mode == 'pre':
            feat = query_feat 
        else:
            output_sparse = geonet(input_sparse)
            output_sparse = output_sparse.reshape(B, N, -1)
            output_sparse = output_sparse[:,-1,:]
            output_sparse = spar.sparse_ln(output_sparse)
            feat = spar.fuser(query_feat, output_sparse)

        feat = F.normalize(feat, dim=-1)                                            # [B, D]
        cand_feat = spar.location_encoder(candidate_poses.view(B * M, 6), mode='finetune')
        cand_feat = F.normalize(cand_feat, dim=-1)
        cand_feat = cand_feat.view(B, M, -1)                                        # [B, M, D]

        scores = torch.bmm(
            feat.unsqueeze(1),                                                      # [B, 1, D]
            cand_feat.transpose(1, 2)                                               # [B, D, M]
        ).squeeze(1)                                                                # [B, M]

        scores = scores * spar.logit_scale.exp()
        scores_np = scores.cpu().numpy()                                            # [B, M]
        dists_np = dist_errs.cpu().numpy()                                          # [B, M-1]
        all_pos_scores.append(scores_np[:, 0])      
        all_neg_scores.append(scores_np[:, 1:].flatten())

        sort_idx = np.argsort(-scores_np, axis=1)
        ranks = np.where(sort_idx == 0)[1] + 1                                      # 1-based ranking
        all_ranks.append(ranks)
        batch_gt_scores = scores_np[:, 0]
        batch_gt_dists = np.zeros_like(batch_gt_scores)
        batch_neg_scores = scores_np[:, 1:].flatten()
        batch_neg_dists = dists_np.flatten()

        all_plot_scores.append(np.concatenate([batch_gt_scores, batch_neg_scores]))
        all_plot_dists.append(np.concatenate([batch_gt_dists, batch_neg_dists]))

    all_ranks = np.concatenate(all_ranks)                                           # [Total_Samples]
    all_pos_scores = np.concatenate(all_pos_scores)                                 # [Total_Samples]
    all_neg_scores = np.concatenate(all_neg_scores)                                 # [Total_Samples * (M-1)]
    global_plot_scores = np.concatenate(all_plot_scores)
    global_plot_dists = np.concatenate(all_plot_dists)
    
    r1 = np.mean(all_ranks <= 1) * 100
    r3 = np.mean(all_ranks <= 3) * 100
    r5 = np.mean(all_ranks <= 5) * 100
    mrr = np.mean(1.0 / all_ranks) * 100                                            # MRR (Mean Reciprocal Rank)
    mr = np.mean(all_ranks)                                                         # Mean Rank
    accelerator.print(f"\n===== Hard Negative Discrimination Results (M={M}) =====")
    accelerator.print(f"R@1 : {r1:.2f}%")
    accelerator.print(f"R@3 : {r3:.2f}%")
    accelerator.print(f"R@5 : {r5:.2f}%")
    accelerator.print(f"MRR : {mrr:.2f}%")
    accelerator.print(f"Mean Rank: {mr:.2f}")
    accelerator.print("======================================================\n")
    results = {
        "r1": r1, "r3": r3, "r5": r5, "mrr": mrr, "mr": mr,
        "pos_scores": all_pos_scores,
        "neg_scores": all_neg_scores,
        "plot_scores": global_plot_scores,
        "plot_dists": global_plot_dists
    }

    return results


@torch.no_grad()
def test_global(cfg, gallery_source, test_loader, model, accelerator, training_mode, dist_threshold=25.0):
    spar, rangeimg_extractor, geonet = model
    device = accelerator.device
    
    all_gt_poses = None
    accelerator.print(">>> Extracting global poses features for retrieval test...")
    # gallery_source is either a DataLoader over the database split or the
    # dataset itself; in both cases the pose table can be read directly.
    gallery_dataset = getattr(gallery_source, "dataset", gallery_source)
    gallery_getter = getattr(gallery_dataset, "gallery_poses", None)
    if callable(gallery_getter):
        all_gt_poses = gallery_getter()
    if all_gt_poses is not None:
        all_gt_poses = all_gt_poses.to(device, non_blocking=True)
        accelerator.print(f">>> Gallery poses read directly from the dataset: {all_gt_poses.shape[0]} frames")
    else:
        all_gt_poses = []
        for batch in tqdm(gallery_source, total=len(gallery_source), ncols=80, desc="Extracting"):
            poses        = batch["pose"].to(device, non_blocking=True)
            gt_poses     = poses[:, -1]
            all_gt_poses.append(gt_poses)
        all_gt_poses = torch.cat(all_gt_poses, dim=0)

    all_query_feats = []
    all_query_gt = []
    accelerator.print(">>> Extracting global features for retrieval test...")
    for batch in tqdm(test_loader, total=len(test_loader), ncols=80, desc="Extracting"):
        images = batch["image"].to(device, non_blocking=True)
        poses  = batch["pose"].to(device, non_blocking=True)
        input_sparse = ME.SparseTensor(
            features=batch['feats'].to(device).float(),
            coordinates=batch['coords'].to(device)
        )
        B, N = images.shape[:2]
        query_images = images[:, -1]
        gt_poses     = poses[:, -1]
        query_feat, _ = rangeimg_extractor(query_images)
        query_feat = spar.image_encoder(query_feat)
        query_feat = spar.image_ln(query_feat)
        if training_mode == 'pre':
            feat = query_feat 
        else:
            output_sparse = geonet(input_sparse)
            output_sparse = output_sparse.reshape(B, N, -1)
            output_sparse = output_sparse[:,-1,:]
            output_sparse = spar.sparse_ln(output_sparse)
            feat = spar.fuser(query_feat, output_sparse)
        feat = F.normalize(feat, dim=-1)
        all_query_feats.append(feat)
        all_query_gt.append(gt_poses)

    all_query_feats = torch.cat(all_query_feats, dim=0)
    all_query_gt = torch.cat(all_query_gt, dim=0)

    N_samples = all_gt_poses.shape[0]
    accelerator.print(">>> Encoding all map poses...")
    gallery_feats = []
    batch_size = 256
    for i in range(0, N_samples, batch_size):
        batch_poses = all_gt_poses[i : i + batch_size]
        curr_feats = spar.location_encoder(batch_poses, mode='finetune')
        curr_feats = F.normalize(curr_feats, dim=-1)
        gallery_feats.append(curr_feats)
        
    gallery_feats = torch.cat(gallery_feats, dim=0)

    accelerator.print(f">>> Computing metrics in batches (N={N_samples})...,dist_threshold={dist_threshold}m")
    recall_1_count = 0
    recall_5_count = 0
    recall_10_count = 0
    all_gt_coords = all_gt_poses[:, :3] 
    query_batch_size = 256 
    pose_stats = get_pose_stats_path(cfg.train_spar.dataset)
    pose_m, pose_s = np.loadtxt(pose_stats)
    pose_m = pose_m.reshape(1, 3)
    pose_s = pose_s.reshape(1, 3)
    top_k = 10

    for i in tqdm(range(0, all_query_feats.shape[0], query_batch_size), desc="Global Eval", ncols=80):
        query_batch = all_query_feats[i : i + query_batch_size]                                         # [B, D]
        current_B = query_batch.shape[0]                                        
        sim_batch = torch.matmul(query_batch, gallery_feats.T)                                          # [B, Total]
        _, topk_indices = torch.topk(sim_batch, k=top_k, dim=1)                                         # [B, 20]
        retrieved_coords = all_gt_coords[topk_indices]                                                  # [B, 20, 3]
        gt_batch = all_query_gt[:,:3][i : i + query_batch_size]                                         # [B, 3]
        gt_batch_np = gt_batch.cpu().numpy()                                                            # [B, 3]
        retrieved_coords_np = retrieved_coords.cpu().numpy()                                            # [B, 20, 3]
        
        gt_batch_np = gt_batch_np * pose_s + pose_m
        retrieved_coords_np = retrieved_coords_np * pose_s + pose_m
        dists_list = []
        for b_idx in range(current_B):
            row_dists = []
            gt_p = gt_batch_np[b_idx]                                                                   # [3,]
            for k_idx in range(top_k):
                pred_p = retrieved_coords_np[b_idx, k_idx]                                              # [3,]
                error = val_translation(pred_p, gt_p) 
                row_dists.append(error)
            dists_list.append(row_dists)
        dists_np = np.array(dists_list)                                                                 # [B, 20]

        for r in range(current_B):
            if dists_np[r, 0] <= dist_threshold:
                recall_1_count += 1
            if np.any(dists_np[r, :5] <= dist_threshold):
                recall_5_count += 1
            if np.any(dists_np[r, :10] <= dist_threshold):
                recall_10_count += 1
        
        del sim_batch, retrieved_coords, topk_indices

    r1 = recall_1_count / all_query_gt.shape[0] * 100
    r5 = recall_5_count / all_query_gt.shape[0] * 100
    r10 = recall_10_count / all_query_gt.shape[0] * 100
    
    accelerator.print(f"\n===== Global Retrieval Results (N={N_samples}, Thresh={dist_threshold}m) =====")
    accelerator.print(f"R@1 : {r1:.2f}%")
    accelerator.print(f"R@5 : {r5:.2f}%")
    accelerator.print(f"R@10: {r10:.2f}%")
    accelerator.print("============================================================\n")

    return {"r1": r1, "r5": r5, "r10": r10}



def test_cfg(name, epoch=None, out_dir=None, check_data=False, overrides=()):
    # ========== init config ==========

    cfg = OmegaConf.load(name)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([str(item) for item in overrides]))
    resolve_training_config(cfg)
    seed_all_random_engines(cfg.seed)

    save_dir = os.path.join(cfg.train_spar.savedir, cfg.train_spar.name, "checkpoints")
    ckpt_dir = save_dir
    if out_dir is None:
        out_dir = cfg.get("exp_dir", None) or os.path.join(cfg.train_spar.savedir, cfg.train_spar.name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    devrun = cfg.train_spar.get("dev_run", False)
    if epoch is None:
        latest = find_latest_epoch(ckpt_dir)
        if latest is None:
            epochs = cfg.train_spar.epochs if devrun is False else 2
            last_epoch = epochs - 1
            print(f"[WARN] no spar/geo weight pair in {ckpt_dir}; falling back to epoch {last_epoch}")
        else:
            last_epoch = latest
            print(f"[info] newest spar/geo weight pair in {ckpt_dir}: epoch {last_epoch}")
    else:
        last_epoch = int(epoch)
        print(f"[info] evaluating epoch {last_epoch} from {ckpt_dir}")

    #  init Accelerator
    accelerator = Accelerator(even_batches=False, device_placement=True)
    device = accelerator.device
    accelerator.print(f"Using device: {device}, mixed_precision: {accelerator.mixed_precision}")

    
    # ========== init model and data ==========
    rangeimg_extractor = instantiate(cfg.MODEL.IMAGE_FEATURE_EXTRACTOR, _recursive_=False)
    rangeimg_extractor = load_ckpt(rangeimg_extractor, cfg, accelerator)
    rangeimg_extractor = rangeimg_extractor.to(accelerator.device)
    for param in rangeimg_extractor.parameters():
        param.requires_grad = False
    rangeimg_extractor.eval()  # fixed during dual stages
    
    spar = SPAR()
    spar_path = cfg.get('spar_weights') or os.path.join(ckpt_dir, f"{last_epoch}_spar_weights.pth")
    print(spar_path)
    _, _ = spar.load_state_dict(torch.load(spar_path, map_location="cpu"), strict=True)
    spar = spar.to(accelerator.device)
    for param in spar.parameters():
        param.requires_grad = False
    spar.eval()
    
    geonet = FineGrainedMinkUNet(in_channels=5, out_channels=512, dimension=3)    
    geo_path  = cfg.get('geo_weights')  or os.path.join(ckpt_dir, f"{last_epoch}_geo_weights.pth")
    print(geo_path)
    _, _ = geonet.load_state_dict(torch.load(geo_path, map_location="cpu"), strict=True)
    geonet = geonet.to(accelerator.device)
    for param in geonet.parameters():
        param.requires_grad = False
    geonet.eval()
    print(next(geonet.parameters()).device)

    # data
    if cfg.train_spar.num_workers > 0:
        persistent_workers = cfg.train_spar.persistent_workers
    else:
        persistent_workers = False
    test_dataset = MF(cfg.train_spar.dataset, cfg, split="test", voxel=True, augment=False)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=cfg.train_spar.val_batch_size,
                                                num_workers=cfg.train_spar.num_workers, pin_memory=cfg.train_spar.pin_memory,
                                                collate_fn=mf_collate_fn,
                                                persistent_workers=persistent_workers, shuffle=False)
    shuffle_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=cfg.train_spar.val_batch_size,
                                        num_workers=cfg.train_spar.num_workers, pin_memory=cfg.train_spar.pin_memory,
                                        collate_fn=mf_collate_fn,
                                        persistent_workers=persistent_workers, shuffle=True)
    
    database_set = MF(cfg.train_spar.dataset, cfg, split="train", voxel=False, augment=False)

    spar, rangeimg_extractor, geonet, test_dataloader = accelerator.prepare(spar, rangeimg_extractor, geonet, test_dataloader)
    accelerator.print(colorama.Fore.CYAN + f"Starting Testing " + colorama.Style.RESET_ALL)

    model = (spar, rangeimg_extractor,geonet)
    
    print(os.path.splitext(name)[0]+'_'+cfg.train_spar.name)

    results = {}
    results["score_distance_correlation"] = test_score_distance_correlation(model, shuffle_dataloader, 
                                                                            device, cfg.train_spar.name, out_dir, plot=True)
    
    results["local"] = test_local(test_dataloader, model, accelerator, training_mode='finetune', seed=cfg.seed)
    results["global"] = test_global(cfg, database_set, test_dataloader, 
                                    model, accelerator, 'finetune', dist_threshold=cfg.train_spar.dist_threshold)
    summary = {
        "config": str(name),
        "experiment": str(cfg.train_spar.name),
        "epoch": int(last_epoch),
        "training_mode": "finetune",
        "dist_threshold": float(cfg.train_spar.dist_threshold),
        "num_test_frames": len(test_dataset),
        "checkpoints": {"spar": spar_path, "geo": geo_path},
        "metrics": {key: {k: v for k, v in value.items()
                            if k not in ("pos_scores", "neg_scores", "plot_scores", "plot_dists")}
                    for key, value in results.items()},
        }
    metrics_path = os.path.join(out_dir, f"metrics_{cfg.train_spar.name}_epoch{last_epoch}.json")
    with open(metrics_path, "w") as handle:
        json.dump(_jsonable(summary), handle, indent=2, ensure_ascii=False)
    
        accelerator.print("===== Summary =====")
        accelerator.print(f"epoch                : {last_epoch}")
        accelerator.print(f"local  R@1/R@3/R@5   : {results['local']['r1']:.2f} / {results['local']['r3']:.2f} / {results['local']['r5']:.2f}")
        accelerator.print(f"local  MRR/MR        : {results['local']['mrr']:.4f} / {results['local']['mr']:.2f}")
        accelerator.print(f"global R@1/R@5/R@10  : {results['global']['r1']:.2f} / {results['global']['r5']:.2f} / {results['global']['r10']:.2f}")
        accelerator.print(f"score/distance pearson: {results['score_distance_correlation']['pearson']:.4f}")
        accelerator.print(f"metrics json         : {metrics_path}")
        return summary
    

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate trained SPAR/Geo weights on the test split.")
    parser.add_argument("--config", default="cfgs/nclt.yaml", help="Experiment yaml (default: cfgs/nclt.yaml).")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Checkpoint epoch to evaluate (default: newest spar/geo pair on disk).")
    parser.add_argument("--out-dir", default=None,
                        help="Directory for plots and the metrics json (default: cfg.exp_dir).")
    parser.add_argument("overrides", nargs="*", metavar="key=value",
                        help="Hydra-style overrides, e.g. train_spar.name=pre72_fine64")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    test_cfg(args.config, epoch=args.epoch, out_dir=args.out_dir, overrides=args.overrides)
    #test_cfg("cfgs/oxford.yaml")
