import sys
from pathlib import Path

# Allow direct execution with python scripts/<entrypoint>.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import time
import matplotlib
import os.path as osp
#matplotlib.use('Agg')

from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig
from utils.pose_stats import get_pose_stats_path
from utils.train_util import *
from utils.utils import seed_all_random_engines
from utils.pose_util import qexp, val_translation, val_rotation
from datasets.composition import MF
from tensorboardX import SummaryWriter
from tqdm import tqdm
import colorama

TOTAL_ITERATIONS = 0

def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()
    #print(out_str)


def test(cfg: DictConfig):
    # NOTE carefully double check the instruction from huggingface!
    global TOTAL_ITERATIONS
    OmegaConf.set_struct(cfg, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Instantiate the model
    model = instantiate(cfg.MODEL, _recursive_=False)
    print("model done")
    eval_dataset = MF(cfg.train.dataset, cfg, split='eval', augment=False)

    ckpt_path = os.path.join(cfg.ckpt)
    if os.path.isfile(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint, strict=True)
        print(f"Loaded checkpoint from: {ckpt_path}")
    else:
        raise ValueError(f"No checkpoint found at: {ckpt_path}")

    if cfg.train.num_workers > 0:
        persistent_workers = cfg.train.persistent_workers
    else:
        persistent_workers = False

    eval_dataloader = torch.utils.data.DataLoader(eval_dataset, batch_size=cfg.train.val_batch_size,
                                                num_workers=cfg.train.num_workers, pin_memory=cfg.train.pin_memory,
                                                persistent_workers=persistent_workers, shuffle=False)  # collate

    # Move model and images to the GPU
    model = model.to(device)

    # Evaluation Mode
    model.eval()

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

    for step, batch in enumerate(tqdm(eval_dataloader, ncols=100)):
        val_pose = batch["pose"][:, -1, :]
        start_idx = step * cfg.train.val_batch_size
        end_idx = min((step + 1) * cfg.train.val_batch_size, len(eval_dataset))
        gt_translation[start_idx:end_idx, :] = val_pose[:, :3].numpy() * pose_s + pose_m
        gt_rotation[start_idx:end_idx, :] = np.asarray([qexp(q) for q in val_pose[:, 3:].numpy()])
        images = batch["image"].to(device)
        with torch.no_grad():
            predictions = model(images, sampling_timesteps=cfg.sampling_timesteps, training=False)
        # predicted pose
        pred = predictions['pred_pose']
        s = pred.size()     # out.shape = [B, N, 6]
        pred_t = pred[..., :3]
        pred_q = pred[..., 3:]
        # last frame
        pred_t = pred_t.view(s[0], s[1], 3)
        pred_q = pred_q.view(s[0], s[1], 3)
        pred_t = pred_t[:, -1, :]
        pred_q = pred_q[:, -1, :]

        # RTE / RRE
        pred_translation[start_idx:end_idx, :] = pred_t.cpu().numpy() * pose_s + pose_m
        pred_rotation[start_idx:end_idx, :] = np.asarray([qexp(q) for q in pred_q.cpu().numpy()])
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
    std_ATE = np.std(error_t,ddof=1)
    std_ARE = np.std(error_q,ddof=1)
    median_ATE = np.median(error_t)
    median_ARE = np.median(error_q)

    log_string('Mean Position Error(m): %f' % mean_ATE)
    log_string('Mean Orientation Error(degrees): %f' % mean_ARE)
    log_string('Standard Deviation Position Error(m): %f' % std_ATE)
    log_string('Standard Deviation Orientation Error(degrees): %f' % std_ARE)
    log_string('Median Position Error(m): %f' % median_ATE)
    log_string('Median Orientation Error(degrees): %f' % median_ARE)
    
    print(colorama.Fore.RED + f"Sampling Timesteps: {cfg.sampling_timesteps}" + colorama.Style.RESET_ALL + "\n" +
            colorama.Fore.CYAN +  f"ATE         : {mean_ATE:.4f} ± {std_ATE:.4f}\n" +
            colorama.Fore.GREEN + f"Rotation    : {mean_ARE:.4f} ± {std_ARE:.4f}\n" +
            colorama.Style.RESET_ALL)

    val_writer.add_scalar('MeanATE', mean_ATE, TOTAL_ITERATIONS)
    val_writer.add_scalar('MeanARE', mean_ARE, TOTAL_ITERATIONS)
    val_writer.add_scalar('MedianATE', median_ATE, TOTAL_ITERATIONS)
    val_writer.add_scalar('MedianARE', median_ARE, TOTAL_ITERATIONS)

    # trajectory  scatter
    real_pose = pred_translation - pose_m
    gt_pose = gt_translation - pose_m
    
    fig = plt.figure()
    plt.scatter(gt_pose[:, 1], gt_pose[:, 0], s=1, c='black')
    plt.scatter(real_pose[:, 1], real_pose[:, 0], s=1, c='red')
    plt.xlabel('x [m]')
    plt.ylabel('y [m]')
    plt.plot(gt_pose[0, 1], gt_pose[0, 0], 'y*', markersize=10)
    image_filename = os.path.join(os.path.expanduser(cfg.exp_dir), '{:s}.png'.format('trajectory'))
    fig.savefig(image_filename, dpi=200, bbox_inches='tight')

    # save error and trajectory
    error_t_filename = osp.join(cfg.exp_dir, 'error_t.txt')
    error_q_filename = osp.join(cfg.exp_dir, 'error_q.txt')
    pred_t_filename = osp.join(cfg.exp_dir, 'pred_t.txt')
    gt_t_filename = osp.join(cfg.exp_dir, 'gt_t.txt')
    pred_q_filename = osp.join(cfg.exp_dir, 'pred_q.txt')
    gt_q_filename = osp.join(cfg.exp_dir, 'gt_q.txt')
    np.savetxt(error_t_filename, error_t, fmt='%8.7f')
    np.savetxt(error_q_filename, error_q, fmt='%8.7f')
    np.savetxt(pred_t_filename, real_pose, fmt='%8.7f')
    np.savetxt(gt_t_filename, gt_pose, fmt='%8.7f')
    np.savetxt(pred_q_filename, pred_rotation, fmt='%8.7f')
    np.savetxt(gt_q_filename, gt_rotation, fmt='%8.7f')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate VeLoc poses.')
    parser.add_argument('--config', default='cfgs/nclt.yaml')
    args, overrides = parser.parse_known_args()
    conf = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    os.makedirs(conf.exp_dir,exist_ok=True)
    LOG_FOUT = open(os.path.join(conf.exp_dir, 'log.txt'), 'w')
    LOG_FOUT.write(str(conf) + '\n')
    val_writer = SummaryWriter(os.path.join(conf.exp_dir, 'valid'))
    # 5 cpu core
    torch.set_num_threads(5)
    test(conf)