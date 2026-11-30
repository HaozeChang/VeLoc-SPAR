import sys
from pathlib import Path

# Allow direct execution with python scripts/<entrypoint>.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.pose_util import qexp, val_translation, val_rotation
from utils.utils import seed_all_random_engines
from utils.train_util import *

# ── stdlib ──────────────────────────────────────────
import os
import os.path as osp
import time
from collections import OrderedDict

# ── third-party ─────────────────────────────────────
import colorama
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import MinkowskiEngine as ME


from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

# ── dataset ──
from datasets.baseloader import mf_collate_fn
from datasets.composition import MF
from models.spar.spar import SPAR
from models.spar.geonet import FineGrainedMinkUNet

from utils.pose_stats import get_pose_stats_path
from utils.train_util import *
from utils.utils import seed_all_random_engines
from utils.pose_util import qexp, val_translation, val_rotation
from utils.spar_utils import load_ckpt


TOTAL_ITERATIONS = 0

def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()

def compute_sparsification_curve(error_t, error_q,scores, intervals=10):
    n = len(error_t)
    sorted_indices = np.argsort(scores)
    sorted_errors_t = error_t[sorted_indices]
    sorted_errors_q = error_q[sorted_indices]
    rejection_rates = np.linspace(0, 0.5, intervals) 
    avg_errors_t = []
    avg_errors_q = []
    
    for r in rejection_rates:
        n_keep = int(n * (1 - r))
        if n_keep == 0: break
        curr_errors_t = sorted_errors_t[-n_keep:]
        curr_errors_q = sorted_errors_q[-n_keep:]
        avg_errors_t.append(np.mean(curr_errors_t))
        avg_errors_q.append(np.mean(curr_errors_q))
    return rejection_rates,avg_errors_t,avg_errors_q

def save_traj_plot(gt, pred, save_path,filename):
    fig = plt.figure()
    plt.scatter(gt[:, 1], gt[:, 0], s=1, c='black')
    plt.scatter(pred[:, 1], pred[:, 0], s=1, c='red')
    plt.xlabel('x [m]')
    plt.ylabel('y [m]')
    if len(gt) > 0:
        plt.plot(gt[0, 1], gt[0, 0], 'y*', markersize=10)
    fig.savefig(os.path.join(save_path, filename), dpi=200, bbox_inches='tight')
    plt.show()
    plt.close(fig)

def test_fail_detection(cfg: DictConfig):
    global TOTAL_ITERATIONS
    OmegaConf.set_struct(cfg, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ========== init model and data ==========

    model = instantiate(cfg.MODEL, _recursive_=False)
    ckpt_path = os.path.join(cfg.ckpt)
    if os.path.isfile(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint, strict=True)
        print(f"Loaded checkpoint from: {ckpt_path}")
    else:
        raise ValueError(f"No checkpoint found at: {ckpt_path}")
    model.eval()  # set to eval mode
    model = model.to(device)

    rangeimg_extractor = instantiate(cfg.MODEL.IMAGE_FEATURE_EXTRACTOR, _recursive_=False)
    rangeimg_extractor = load_ckpt(rangeimg_extractor, cfg).to(device)
    for param in rangeimg_extractor.parameters():
        param.requires_grad = False
    rangeimg_extractor.eval()  # fixed during dual stages

    spar = SPAR()
    spar_ckpt = cfg.spar_weights
    if not os.path.exists(spar_ckpt):
        raise FileNotFoundError(f"spar weights not found: {spar_ckpt}")
    full_state_dict = torch.load(spar_ckpt, map_location="cpu")
    spar.load_state_dict(full_state_dict, strict=True)
    for param in spar.parameters():
        param.requires_grad = False
    spar.eval()
    spar = spar.to(device)

    geonet = FineGrainedMinkUNet(in_channels=5, out_channels=512, dimension=3)
    geo_ckpt = cfg.geo_weights
    if not os.path.exists(geo_ckpt):
        raise FileNotFoundError(f"GeoNet weights not found: {geo_ckpt}")
    full_state_dict = torch.load(geo_ckpt, map_location="cpu")
    geonet.load_state_dict(full_state_dict, strict=True)
    for param in geonet.parameters():
        param.requires_grad = False
    geonet.eval()
    geonet = geonet.to(device)
    
    print("model done")

    # data
    if cfg.train.num_workers > 0:
        persistent_workers = cfg.train.persistent_workers
    else:
        persistent_workers = False

    eval_dataset = MF(cfg.train.dataset, cfg, split='eval', voxel=True, augment=False)
    eval_dataloader = torch.utils.data.DataLoader(eval_dataset, batch_size=cfg.train_spar.val_batch_size,
                                            num_workers=cfg.train.num_workers, pin_memory=cfg.train.pin_memory,
                                            persistent_workers=persistent_workers,
                                            collate_fn=mf_collate_fn, shuffle=False)  # collate

    # Seed random engines
    seed_all_random_engines(cfg.seed)

    # pose mean and std
    pose_stats = get_pose_stats_path(cfg.train.dataset)
    pose_m, pose_s = np.loadtxt(pose_stats)

    # results
    gt_translation = np.zeros((len(eval_dataset), 3))
    pred_translation = np.zeros((len(eval_dataset), 3))
    
    gt_rotation = np.zeros((len(eval_dataset), 4))
    pred_rotation = np.zeros((len(eval_dataset), 4))
    
    error_t = np.zeros(len(eval_dataset))
    error_q = np.zeros(len(eval_dataset))
    
    scores = np.zeros(len(eval_dataset))
    
    torch.cuda.empty_cache()
    
    for step, batch in enumerate(tqdm(eval_dataloader, ncols=100)):
        val_pose = batch["pose"][:, -1, :].to(device)
        images = batch["image"].to(device)
        B, N = batch["image"].shape[0], batch["image"].shape[1]
        scan = ME.SparseTensor(
            features=batch['feats'].to(device).float(),
            coordinates=batch['coords'].to(device))
        
        start_idx = step * cfg.train_spar.val_batch_size
        end_idx   = min((step + 1) * cfg.train_spar.val_batch_size, len(eval_dataset))
        gt_translation[start_idx:end_idx, :] = (val_pose[:, :3].cpu().numpy() * pose_s + pose_m)
        gt_rotation[start_idx:end_idx, :]    = np.asarray([qexp(q) for q in val_pose[:, 3:].cpu().numpy()])
        
        with torch.no_grad():
            predictions = model(image=images, sampling_timesteps=cfg.sampling_timesteps, training=False)
            feat, _ = rangeimg_extractor(images[:, -1, ...])
            output_sparse = geonet(scan)
            output_sparse = output_sparse.reshape(B, N, -1)
            output_sparse = output_sparse[:,-1,:]

        pred = predictions["pred_pose"]
        s = pred.size()
        pred_t = pred[..., :3]
        pred_q = pred[..., 3:]
        pred_t = pred_t.view(s[0], s[1], 3)
        pred_q = pred_q.view(s[0], s[1], 3)
        pred_t = pred_t[:, -1, :]
        pred_q = pred_q[:, -1, :]

        logits_all = spar(feat, pred[:,-1,:], output_sparse, mode='finetune')
        scores[start_idx:end_idx] = logits_all.diagonal().cpu().numpy()
        
        # RTE / RRE
        pred_translation[start_idx:end_idx, :] = pred_t.cpu().numpy() * pose_s + pose_m
        pred_rotation[start_idx:end_idx, :]    = np.asarray([qexp(q) for q in pred_q.cpu().numpy()])
        error_t[start_idx:end_idx] = np.asarray([val_translation(p, q) for p, q in zip(pred_translation[start_idx:end_idx, :],
                                                                                        gt_translation[start_idx:end_idx, :])])
        error_q[start_idx:end_idx] = np.asarray([val_rotation(p, q) for p, q in zip(pred_rotation[start_idx:end_idx, :],
                                                                                    gt_rotation[start_idx:end_idx, :])])

        log_string('MeanTE(m): %f' % np.mean(error_t[start_idx:end_idx], axis=0))
        log_string('MeanRE(degrees): %f' % np.mean(error_q[start_idx:end_idx], axis=0))
        log_string('MedianTE(m): %f' % np.median(error_t[start_idx:end_idx], axis=0))
        log_string('MedianRE(degrees): %f' % np.median(error_q[start_idx:end_idx], axis=0))

    mean_ATE = np.mean(error_t)
    mean_ARE = np.mean(error_q)
    log_string('Mean Position Error(m): %f' % mean_ATE)
    log_string('Mean Orientation Error(degrees): %f' % mean_ARE)

    real_pose = pred_translation - pose_m
    gt_pose = gt_translation - pose_m

    save_path = os.path.expanduser(cfg.exp_dir)
    np.savetxt(osp.join(cfg.exp_dir, 'error_t.txt'), error_t, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'error_q.txt'), error_q, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'pred_t.txt'), real_pose, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'gt_t.txt'), gt_pose, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'pred_q.txt'), pred_rotation, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'gt_q.txt'), gt_rotation, fmt='%8.7f')


    rates, veloc_errs_t, veloc_errs_q = compute_sparsification_curve(error_t, error_q, scores)
    mask = scores > np.percentile(scores, 10)
    save_traj_plot(gt_pose, real_pose, save_path, 'trajectory_all.png')
    save_traj_plot(gt_pose, real_pose[mask], save_path, 'trajectory_filtered_90.png')
    np.savetxt(osp.join(cfg.exp_dir, 'rates.txt'), rates, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'veloc_errs_t.txt'), veloc_errs_t, fmt='%8.7f')
    np.savetxt(osp.join(cfg.exp_dir, 'veloc_errs_q.txt'), veloc_errs_q, fmt='%8.7f')
    print("rejection rates: ", rates)
    print("rejection error t: ", veloc_errs_t)
    print("rejection error q: ", veloc_errs_q)

    

if __name__ == '__main__':
    # oxford.yaml / nclt.yaml
    conf = OmegaConf.load('cfgs/nclt.yaml')
    os.makedirs(conf.exp_dir,exist_ok=True)
    LOG_FOUT = open(os.path.join(conf.exp_dir, 'log.txt'), 'w')
    LOG_FOUT.write(str(conf) + '\n')

    torch.set_num_threads(5)    # 5 cpu core
    test_fail_detection(conf)
