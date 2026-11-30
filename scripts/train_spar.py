import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "2")


def parse_config(argv=None):
    parser = argparse.ArgumentParser(
        description="Train SPAR with optional YAML configuration overrides.",
        epilog="Example: python scripts/train_spar.py --config cfgs/nclt.yaml "
               "train_spar.model_split=30 train_spar.batch_size=16",
    )
    parser.add_argument("--config", default="cfgs/nclt.yaml", help="Base YAML configuration.")
    parser.add_argument("--print-config", action="store_true",
                        help="Print the merged configuration and exit without training.")
    parser.add_argument("overrides", nargs="*", metavar="key=value",
                        help="Override configuration values using dotted keys.")
    args = parser.parse_args(argv)
    for override in args.overrides:
        key, separator, _ = override.partition("=")
        if not separator or not key or any(not part for part in key.split(".")):
            parser.error(f"Invalid override {override!r}; expected key=value.")

    from omegaconf import OmegaConf
    from utils.spar_utils import resolve_training_config

    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    try:
        resolve_training_config(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_config:
        print(OmegaConf.to_yaml(cfg))
        parser.exit()
    return cfg


# Handle help and configuration previews before loading training dependencies.
if __name__ == "__main__":
    cli_config = parse_config()

from accelerate import Accelerator
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR

import MinkowskiEngine as ME 

from datasets.composition import MF
from datasets.baseloader import mf_collate_fn
from models.spar.spar import SPAR
from models.spar.geonet import FineGrainedMinkUNet

from tqdm import tqdm
import colorama

from utils.utils import seed_all_random_engines
from utils.spar_utils import resolve_training_config, build_optimizers_and_schedulers, should_evaluate, release_train_dataloader, clip_gradients
from utils.spar_utils import load_ckpt, generate_noise, get_curriculum_noise_range, get_distance_noise
from utils.spar_losses import clip_like_loss, batch_wise_ranking_loss_negatives_only, finetune_ranking_loss
from test_spar import test_local, test_global, test_score_distance_correlation

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter
    except ImportError:
        SummaryWriter = None


def train_one_epoch(epoch, total_epochs, accelerator, 
                    train_dataloader, model, optimizer, device,
                    voxel_size=0.05, criterion=nn.CrossEntropyLoss(), training_mode='pre', clip_grad=1.0):
    
    spar, rangeimg_extractor,geonet= model
    optimizer_pre,optimizer_finetune,scheduler_pre,scheduler_finetune = optimizer

    loss_names = ("loss", "loss_infonce", "loss_rank")
    running_losses = torch.zeros(len(loss_names), device=device)
    num_steps = 0

    if training_mode == 'pre':
        for param in spar.location_encoder.parameters():  # random select 1 out of N frames tuple during pre trian
            param.requires_grad = True
    else:
        for param in spar.location_encoder.capsules[:2].parameters():
            param.requires_grad = False
        for param in spar.location_encoder.capsules[2:].parameters():
            param.requires_grad = True
    
    progress_bar = tqdm(train_dataloader, total=len(train_dataloader), ncols=85, position=1, leave=False, dynamic_ncols=True, disable=not accelerator.is_main_process)

    for _, batch in enumerate(progress_bar):
        images = batch["image"].to(device, non_blocking=True)  # [B, N, 5, 32, 512]
        poses = batch["pose"].to(device, non_blocking=True)    # [B, N, 6] # normalized pose
        input_sparse = ME.SparseTensor(
            features=batch['feats'].to(device).float(), #
            coordinates=batch['coords'].to(device)  # must be INT, shape [N, 5]
        )
        
        B, N = images.size(0), images.size(1)
        if training_mode == 'pre':
            
            random_indices = torch.randint(0, N, (B,), device=device)
            idx_img = random_indices.view(B, 1, 1, 1, 1).expand(-1, 1, *images.shape[2:])
            idx_pose = random_indices.view(B, 1, 1).expand(-1, 1, poses.shape[2])

            images_sampled = torch.gather(images, 1, idx_img).squeeze(1) # [B, 5, 32, 512]
            poses_sampled = torch.gather(poses, 1, idx_pose).squeeze(1)   # [B, 6]

            target_flat_indices = torch.arange(B, device=device) * N + random_indices
            
            # getting data
            raw_coords = input_sparse.C
            spatial_feat = input_sparse.F
            total_old_batches = B * N

            #Mapping Table to map old batch idx such as 15 to new batch idx such as 0 ( init as -1)
            map_tensor = torch.full((total_old_batches,), -1, dtype=torch.long, device=device)
            # filling mapping：map_tensor[selected old id] = new ID(0~B-1)
            map_tensor[target_flat_indices] = torch.arange(B, device=device)

            point_new_batch_ids = map_tensor[raw_coords[:, 0].long()]
            mask = point_new_batch_ids >= 0
            final_feats = spatial_feat[mask]
            final_coords = raw_coords[mask].clone()
            final_coords[:, 0] = point_new_batch_ids[mask]

            scans = ME.SparseTensor(features=final_feats, coordinates=final_coords,
                                    tensor_stride=input_sparse.tensor_stride, device=device)
            # forwarding
            with torch.no_grad():
                feat,_ = rangeimg_extractor(images_sampled)

            
            pose_queue = spar.get_valid_poses_queue().clone().detach()
            poses_in_model = torch.cat([poses_sampled, pose_queue], dim=0)
            spar.dequeue_and_enqueue(poses_sampled.clone().detach())

            optimizer_pre.zero_grad(set_to_none=True)
            logits_img_gps = spar(feat, poses_in_model, mode=training_mode)
            loss_infonce = clip_like_loss(logits_img_gps, criterion=criterion, device=feat.device, symmetric=False)
            loss_rank = batch_wise_ranking_loss_negatives_only(scans, poses_sampled, logits_img_gps, voxel_size=voxel_size)
            
            loss = loss_infonce + 2*loss_rank
            accelerator.backward(loss)
            trainable_params = list(spar.parameters())
            clip_gradients(accelerator, optimizer_pre, trainable_params, clip_grad)
            optimizer_pre.step()
            
        else:
            images_sampled = images[:, -1, ...] # [B, 5, 32, 512]
            gt_poses = poses[:, -1, ...]        # [B, 6] 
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
            
            if epoch >= 40:
                n_fine, n_med = 8, 13
                n_fine, n_med = 11, 10 #use only when training on oxford
            else:
                n_fine, n_med = 11, 10
            n_coarse = 6    # easy
            K = n_coarse+ n_med+ n_fine+ 1
            max_n,min_n = get_curriculum_noise_range(epoch, total_epochs)

            noise_fine = generate_noise(n_fine, min_n, max_n, device, B)
            noise_med = generate_noise(n_med, 5*min_n, 5*max_n, device, B)
            noise_coarse = generate_noise(n_coarse, 0.5, 1.5, device, B)
            cand_fine = gt_poses.unsqueeze(1) + noise_fine
            cand_med = gt_poses.unsqueeze(1) + noise_med
            cand_coarse = gt_poses.unsqueeze(1) + noise_coarse
            poses_sampled = torch.cat([gt_poses.unsqueeze(1), cand_fine, cand_med, cand_coarse], dim=1)

            with torch.no_grad():
                feat, _ = rangeimg_extractor(images_sampled)

            # Encode only the selected last-frame scans.
            output_sparse = geonet(scans)
            optimizer_finetune.zero_grad(set_to_none=True)

            B = feat.shape[0]
            K = poses_sampled.shape[1]
            
            poses_in_model = poses_sampled.view(-1, 6) # Shape: [B*K, 6]
            logits_all = spar(feat, poses_in_model, output_sparse, mode=training_mode)
            logits_3d = logits_all.view(B, B, K) 
            scores = logits_3d.diagonal(dim1=0, dim2=1).transpose(0, 1)
            gt_errors = get_distance_noise(scans, gt_poses, poses_sampled, voxel_size=voxel_size)
            loss_rank = finetune_ranking_loss(scores, gt_errors)

            target = torch.zeros(B, dtype=torch.long, device=device)
            loss_infonce = nn.CrossEntropyLoss()(scores, target)

            loss = loss_infonce+loss_rank
            accelerator.backward(loss)
            trainable_params = list(spar.parameters()) + list(geonet.parameters())
            clip_gradients(accelerator, optimizer_finetune, trainable_params, clip_grad)
            optimizer_finetune.step()
        
        running_losses += torch.stack((loss.detach().float(), loss_infonce.detach().float(), loss_rank.detach().float()))
        num_steps += 1

    if training_mode == 'pre':
        scheduler_pre.step()
    else:
        scheduler_finetune.step()

        
    loss_tensor = running_losses / max(1, num_steps)
    gathered = accelerator.gather_for_metrics(loss_tensor.unsqueeze(0))  # [world_size, 3]
    avg_losses = dict(zip(loss_names, gathered.mean(dim=0).tolist()))
    return avg_losses


def train(name):
    # ========== init config ==========

    cfg = OmegaConf.load(name) if isinstance(name, (str, Path)) else name
    resolve_training_config(cfg)
    seed_all_random_engines(cfg.seed)
    
    dir = cfg.get("exp_dir", None)
    save_dir = os.path.join(cfg.train_spar.savedir, cfg.train_spar.name, "checkpoints")
    os.makedirs(dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    
    devrun = cfg.train_spar.get("dev_run", False)
    epochs = cfg.train_spar.epochs if devrun is False else 2
    model_split = cfg.train_spar.model_split if devrun is False else 1
    start_epoch = 0

    #  init Accelerator
    accelerator = Accelerator(even_batches=False, device_placement=True)
    device = accelerator.device
    accelerator.print(f"Using device: {device}, mixed_precision: {accelerator.mixed_precision}")
    accelerator.print(f"Effective schedule: epochs={epochs}, model_split={model_split}, dev_run={devrun}, "
                      f"batch(pre/finetune/val)={cfg.train_spar.batch_size}/"
                      f"{cfg.train_spar.finetune_batch_size}/{cfg.train_spar.val_batch_size}")

    # tensorboard logging
    tb_dir = os.path.join(cfg.train_spar.savedir, cfg.train_spar.name, "tb")
    if SummaryWriter is None:
        writer = None
        if accelerator.is_main_process:
            accelerator.print(colorama.Fore.YELLOW +
                              "[WARN] tensorboard/tensorboardX not installed; TB logging disabled. "
                              "Install with: pip install tensorboardX" + colorama.Style.RESET_ALL)
    elif accelerator.is_main_process:
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(tb_dir)
        accelerator.print(f"TensorBoard logs: {tb_dir}")
    else:
        writer = None

    # ========== init model and data ==========

    rangeimg_extractor = instantiate(cfg.MODEL.IMAGE_FEATURE_EXTRACTOR, _recursive_=False)
    rangeimg_extractor = load_ckpt(rangeimg_extractor, cfg, accelerator)
    rangeimg_extractor = rangeimg_extractor.to(accelerator.device)
    for param in rangeimg_extractor.parameters():
        param.requires_grad = False
    rangeimg_extractor.eval()  # fixed during dual stages
    
    spar = SPAR()
    spar = spar.to(accelerator.device)
    geonet = FineGrainedMinkUNet(in_channels=5, out_channels=512, dimension=3)
    geonet = geonet.to(accelerator.device)

    # data
    if cfg.train_spar.num_workers > 0:
        persistent_workers = cfg.train_spar.persistent_workers
    else:
        persistent_workers = False
    train_dataset = MF(cfg.train_spar.dataset, cfg, split="train", voxel=True, augment=True)
    test_dataset = MF(cfg.train_spar.dataset, cfg, split="test", voxel=True, augment=False)

    train_dataloader_pre = torch.utils.data.DataLoader(train_dataset,
                                        batch_size=cfg.train_spar.batch_size,num_workers=cfg.train_spar.num_workers,
                                        pin_memory=cfg.train_spar.pin_memory,persistent_workers=persistent_workers,
                                        collate_fn=mf_collate_fn,
                                        prefetch_factor=2 if cfg.train_spar.num_workers != 0 else None,
                                        shuffle=True,drop_last=True)
    train_dataloader_finetune = torch.utils.data.DataLoader(train_dataset,
                                        batch_size=cfg.train_spar.finetune_batch_size,num_workers=cfg.train_spar.num_workers,
                                        pin_memory=cfg.train_spar.pin_memory,persistent_workers=persistent_workers,
                                        collate_fn=mf_collate_fn,
                                        prefetch_factor=2 if cfg.train_spar.num_workers != 0 else None,
                                        shuffle=True,drop_last=True)
    accelerator.print(f"Batch size: pre={cfg.train_spar.batch_size} "
                f"({len(train_dataloader_pre)} steps/epoch), "
                f"finetune={cfg.train_spar.finetune_batch_size} "
                f"({len(train_dataloader_finetune)} steps/epoch), "
                f"val={cfg.train_spar.val_batch_size}")
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=cfg.train_spar.val_batch_size,
                                                num_workers=cfg.train_spar.num_workers, pin_memory=cfg.train_spar.pin_memory,
                                                collate_fn=mf_collate_fn,
                                                persistent_workers=persistent_workers, shuffle=False)
    if writer is not None and cfg.train_spar.get("tb_corr", False):
        shuffle_dataset = MF(cfg.train_spar.dataset, cfg, split="train", voxel=True, augment=False)
        shuffle_dataloader = torch.utils.data.DataLoader(shuffle_dataset, batch_size=cfg.train_spar.val_batch_size,
                                            num_workers=cfg.train_spar.num_workers, pin_memory=cfg.train_spar.pin_memory,
                                            collate_fn=mf_collate_fn,
                                            persistent_workers=persistent_workers, shuffle=True, drop_last=True)

    optimizer_pre, optimizer_finetune, scheduler_pre, scheduler_finetune = build_optimizers_and_schedulers(
        cfg.train_spar, spar, geonet, epochs, model_split,
    )

    spar, rangeimg_extractor, geonet, train_dataloader_pre, train_dataloader_finetune, optimizer_pre, optimizer_finetune = accelerator.prepare(
        spar, rangeimg_extractor, geonet, train_dataloader_pre, train_dataloader_finetune,
        optimizer_pre, optimizer_finetune)
    train_dataloaders = {"pre": train_dataloader_pre, "finetune": train_dataloader_finetune}
    optimizer = (optimizer_pre, optimizer_finetune, scheduler_pre, scheduler_finetune)

    # ============  start training ============

    accelerator.print(colorama.Fore.RED + f"Starting Training " + colorama.Style.RESET_ALL)
    epoch_bar = tqdm(range(start_epoch, epochs), initial=start_epoch, total=epochs, dynamic_ncols=True, 
                    desc="Epochs", position=0, leave=True)
    pre_loader_released = False
    
    for epoch in epoch_bar:
        spar.train()
        geonet.train()
        model = (spar, rangeimg_extractor,geonet)    
        if epoch < model_split:
            training_mode = 'pre'
        else:
            training_mode = 'finetune'
            if not pre_loader_released:
                pre_loader_released = True
                try:
                    if release_train_dataloader(train_dataloaders['pre']):
                        accelerator.print("Stopped pretraining dataloader workers; "
                                          f"finetuning runs at batch {cfg.train_spar.finetune_batch_size}")
                except Exception as exc:
                    accelerator.print(f"[WARN] could not stop pretraining dataloader workers: {exc}")
        
        avg_losses = train_one_epoch(epoch, epochs, accelerator, train_dataloaders[training_mode], model, optimizer, device,
                                    voxel_size=0.05, training_mode=training_mode)
        avg_loss = avg_losses["loss"]

        epoch_bar.set_postfix(loss=f"{avg_loss:.4f}", mode=training_mode)

        if writer is not None:
            writer.add_scalar("train/loss", float(avg_loss), epoch)
            for key, value in avg_losses.items():
                writer.add_scalar(f"train/{training_mode}/{key}", value, epoch)
            rank_weight = 2 if training_mode == 'pre' else 1
            writer.add_scalar(f"train/{training_mode}/loss_rank_weighted",
                              rank_weight * avg_losses["loss_rank"], epoch)
            writer.add_scalar("train/lr_pre", optimizer_pre.param_groups[0]["lr"], epoch)
            writer.add_scalar("train/lr_fine", optimizer_finetune.param_groups[0]["lr"], epoch)
            writer.add_scalar("train/finetune_stage", int(training_mode == 'finetune'), epoch)

        if should_evaluate(epoch, epochs, cfg.train_spar.eval_interval, devrun):
            if test_dataloader is not None:
                spar.eval()
                geonet.eval()
                # Release the training pool before evaluation: at batch 64 the
                # cache grows to ~20 GiB, and evaluation allocates ~7 GiB on top.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                model = (spar, rangeimg_extractor,geonet)

                results = test_local(test_dataloader, model, accelerator, training_mode=training_mode, seed=cfg.seed)
                global_results = test_global(cfg, train_dataset, test_dataloader, model, accelerator, training_mode, dist_threshold=cfg.train_spar.dist_threshold)

                if writer is not None:
                    for key in ("r1", "r3", "r5", "mrr", "mr"):
                        writer.add_scalar(f"eval/local_{key}", float(results[key]), epoch)
                    for key in ("r1", "r5", "r10"):
                        writer.add_scalar(f"eval/global_{key}", float(global_results[key]), epoch)

                if writer is not None and cfg.train_spar.get("tb_corr", False):
                    corr = test_score_distance_correlation(model, shuffle_dataloader, device,
                                                        cfg.train_spar.name, dir, plot=False)
                    writer.add_scalar("eval/pearson", corr["pearson"], epoch)
                    writer.add_scalar("eval/spearman", corr["spearman"], epoch)
                
                spar_unwrapped = accelerator.unwrap_model(spar)
                geonet_unwrapped = accelerator.unwrap_model(geonet)

                spar_weights = os.path.join(save_dir, str(epoch)+"_spar_weights.pth")
                geo_weights = os.path.join(save_dir, str(epoch)+"_geo_weights.pth")

                torch.save(spar_unwrapped.state_dict(), spar_weights)
                torch.save(geonet_unwrapped.state_dict(), geo_weights)

    if writer is not None:
        writer.close()

if __name__ == "__main__":
    # nclt / oxford . yaml
    train(cli_config)
