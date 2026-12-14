import argparse
import os
import sys
import shutil
import time
import warnings
from collections import defaultdict
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torchaudio

from omegaconf import DictConfig, ListConfig, OmegaConf
from est_zipformer_like import ZipVoice
from est_zipformer_like.utils.lr_scheduler import Eden
from est_zipformer_like.utils.optim import ScaledAdam
from est_zipformer_like.utils.common import get_parameter_groups_with_lrs
from est_zipformer_like.eval.mos.utmos import UTMOSScore_
from losses.perceptual_loss import PerceptualAudioLoss
from models.soundstream_semantic import SoundStream

from utils.utils import (
    seed_everything, Logger, cal_model_size, to_device, is_primary,
    save_checkpoint, scan_checkpoint, to_float, calculate_metrics
)
from dataloaders.webdatasets import create_webdataset

def build_codec_model(config):
    model = eval(config.generator.name)(**config.generator.config)
    return model

def build_fvq_model(config):
    name = config.name if hasattr(config, 'name') else config.flow.name
    cfg = config.config if hasattr(config, 'config') else config.flow.config
    model_fvq = eval(name)(**cfg)
    return model_fvq

def build_utmos_model(config):
    path = config.eval.Utmos.model_path
    sr = config.sample_rate
    return UTMOSScore_(path, sr)

def prepare_audio(tensor):
    return tensor.squeeze(0).detach().cpu()

def decode_latent_to_waveform(codec_model, latent):
    """
    Decode latent E → waveform through fc_post2 + decoder_2.
    """
    quantized_acoustic = codec_model.fc_post2(latent).transpose(1, 2)
    waveform = codec_model.decoder_2(quantized_acoustic)
    return waveform

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=int, default=1, choices=[1, 2], help='1 for CFM, 2 for CRP')
    parser.add_argument('--local_rank', default=1000000, type=int)
    parser.add_argument('--basic_model_config', default='config/codec_16k_6kbps_v3_vqdp.yaml')
    parser.add_argument('--flow_config', default='config/v4_zipformer/zipformer_191.yaml')
    parser.add_argument('--nq', default=1, type=int)
    parser.add_argument('--exp_model_config', default=None)
    parser.add_argument('--training_file', default=None)
    parser.add_argument('--validation_file', default=None)
    # Webdataset shard urls (e.g. "data/en-clean/tar_files/shard-{000000..000018}.tar").
    parser.add_argument('--train_wds', type=str, default="data/train/shard-{000000..000000}.tar")
    parser.add_argument('--valid_wds', type=str, default="data/valid/shard-000000.tar.gz")
    parser.add_argument('--log_dir', default='ckpt/trial')
    parser.add_argument('--eval_config', default='config/eval.yaml')

    # Stage 2 specific args
    parser.add_argument('--pretrained_ckpt', type=str, default=None)
    parser.add_argument('--stage1_dir', type=str, default=None)
    parser.add_argument('--crp_loss_type', type=str, default=None)
    parser.add_argument('--crp_solver', type=str, default=None)
    parser.add_argument('--crp_n_steps', type=int, default=None)
    parser.add_argument('--feat_mse_weight', type=float, default=None)
    parser.add_argument('--feat_cos_weight', type=float, default=None)
    
    for wk in ['w_hybrid', 'w_stft', 'w_mel', 'w_phase', 'w_sisdr', 'w_l1']:
        parser.add_argument(f'--{wk}', type=float, default=None)

    parser.add_argument('--val_batch_limit', type=int, default=3)
    return parser.parse_args()

def make_log_dir(config, log_root, config_name="config.yaml"):
    os.makedirs(log_root, exist_ok=True)
    ckpt_dir = os.path.join(log_root, "model_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    
    source_file_path = "data/exp/ckpt_00000000.pth"
    if config.stage == 1 and os.path.exists(source_file_path):
        target_path = os.path.join(ckpt_dir, os.path.basename(source_file_path))
        shutil.copy2(source_file_path, target_path)
        
    OmegaConf.save(config, os.path.join(log_root, config_name))

def main():
    args = get_args()
    torch.serialization.add_safe_globals([ListConfig, DictConfig])

    basic_model_config = OmegaConf.load(args.basic_model_config)
    flow_model_config = OmegaConf.load(args.flow_config)

    if args.exp_model_config is not None:
        exp_model_config = OmegaConf.load(args.exp_model_config)
        model_config = OmegaConf.merge(basic_model_config, exp_model_config)
    else:
        model_config = basic_model_config

    eval_config = OmegaConf.load(args.eval_config)
    args.ngpus_per_node = torch.cuda.device_count()
 
    if args.training_file is None:
        args.training_file = model_config.training_file
        args.validation_file = model_config.validation_file

    args = OmegaConf.create(vars(args))
    config = OmegaConf.merge(model_config, args)
    config.flow = flow_model_config
    config.sample_rate = config.generator.config.sample_rate
    config.eval = eval_config

    if config.stage == 2:
        if not config.pretrained_ckpt or not os.path.isfile(config.pretrained_ckpt):
            sys.exit(f"[ERROR] Stage-2 needs a valid --pretrained_ckpt. Found: {config.pretrained_ckpt}")
        if config.stage1_dir is not None:
            stage1_dir = config.stage1_dir.rstrip('/')
        else:
            stage1_dir = os.path.dirname(os.path.dirname(os.path.abspath(config.pretrained_ckpt)))
            
        log_dir = stage1_dir + "_crp"
        config.stage1_dir = stage1_dir
        
        crp_cfg = OmegaConf.to_container(config.flow.get('crp', OmegaConf.create({})), resolve=True)
        config.crp_loss_type    = args.crp_loss_type    if args.crp_loss_type    is not None else crp_cfg.get('loss_type', 'hybrid')
        config.crp_solver       = args.crp_solver       if args.crp_solver       is not None else crp_cfg.get('solver', 'euler')
        config.crp_n_steps      = args.crp_n_steps      if args.crp_n_steps      is not None else crp_cfg.get('n_steps', 10)
        config.feat_mse_weight  = args.feat_mse_weight  if args.feat_mse_weight  is not None else crp_cfg.get('feat_mse_weight', 0.0)
        config.feat_cos_weight  = args.feat_cos_weight  if args.feat_cos_weight  is not None else crp_cfg.get('feat_cos_weight', 0.0)
        
        weight_overrides = {}
        for wk in ['w_hybrid', 'w_stft', 'w_mel', 'w_phase', 'w_sisdr', 'w_l1']:
            cli_val = getattr(args, wk, None)
            yaml_val = crp_cfg.get(wk, None)
            if cli_val is not None: weight_overrides[wk] = cli_val
            elif yaml_val is not None: weight_overrides[wk] = yaml_val
        config.weight_overrides = weight_overrides
    else:
        log_dir = config.log_dir

    config.log_dir = log_dir
    config.model_ckpt_dir = os.path.join(log_dir, 'model_ckpts')

    if config.seed is not None or config.cudnn_deterministic:
        seed_everything(config.seed + int(os.environ.get("LOCAL_RANK", 0)), config.cudnn_deterministic)
 
    make_log_dir(config, config.log_dir)
    main_worker(int(os.environ.get("LOCAL_RANK", 0)), config)


def main_worker(rank, args):
    args.local_rank = rank
    args.distributed = args.ngpus_per_node > 1
    torch.cuda.set_device(rank)

    if args.distributed:
        dist.init_process_group(backend='nccl')

    logger = Logger(args)
    
    if args.stage == 2:
        logger.log_info(f"Stage-1 dir: {args.stage1_dir} | Pretrained ckpt: {args.pretrained_ckpt}")
        logger.log_info(f"CRP Log dir: {args.log_dir}")
    
    codec_model = build_codec_model(args)
    flow_model = build_fvq_model(args)
    utmos_model = build_utmos_model(args)
    args.hop_length = int(codec_model.hop_length)

    logger.log_info(f"\n{'='*10} {'CFM Stage-1 Training' if args.stage == 1 else 'CRP Stage-2 Fine-Tuning'} {'='*10}")
    logger.log_info(cal_model_size(codec_model, 'codec-model'))
    logger.log_info(cal_model_size(flow_model, 'flow-model'))

    if args.distributed:
        flow_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(flow_model)
    
    device = torch.device('cuda', args.local_rank)
    codec_model.to(device)
    codec_model.eval()
    utmos_model.model.to(device)
    utmos_model.model.eval()
    for p in codec_model.parameters():
        p.requires_grad = False

    perceptual_loss_fn = None
    if args.stage == 2:
        perceptual_loss_fn = PerceptualAudioLoss(
            mode=args.crp_loss_type, sample_rate=args.sample_rate, **args.weight_overrides,
        ).to(device)
        
        # Load Stage-1 Pretrained
        ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=False)
        if 'flow_model' in ckpt:
            flow_model.load_state_dict(ckpt['flow_model'])
            codec_model.load_state_dict(ckpt['codec_model'])
        else:
            codec_model.load_state_dict(ckpt)

    flow_model.to(device)
    flow_model.train()

    # Optimizers
    if args.stage == 1:
        optimizer_flow = ScaledAdam(
            get_parameter_groups_with_lrs(flow_model, lr=args.flow.base_lr, include_names=True),
            lr=args.flow.base_lr, clipping_scale=2.0,
        )
        lr_scheduler_f = Eden(
            optimizer_flow, args.flow.lr_scheduler.lr_batches, args.flow.lr_scheduler.lr_epochs, 
            warmup_batches=args.flow.lr_scheduler.warmup_batches, warmup_start=args.flow.lr_scheduler.warmup_start
        )
    else:
        optimizer_flow = getattr(torch.optim, args.flow.optimizer.name)(
            flow_model.parameters(), **args.flow.optimizer.config
        )
        lr_scheduler_f = getattr(torch.optim.lr_scheduler, args.flow.lr_scheduler.name)(
            optimizer_flow, **args.flow.lr_scheduler.config
        )

    if args.distributed:
        flow_model = DDP(flow_model, device_ids=[args.local_rank], find_unused_parameters=(args.stage==2))

    # Checkpoint recovery
    global_steps = 0
    args.last_epoch = -1
    
    if os.path.exists(args.model_ckpt_dir):
        ckpt_file = scan_checkpoint(args.model_ckpt_dir, prefix='ckpt_')
        if ckpt_file:
            ckpt_state_dict = torch.load(ckpt_file, map_location=device, weights_only=False)
            if 'flow_model' in ckpt_state_dict:
                args.last_epoch = ckpt_state_dict['epoch']
                global_steps = ckpt_state_dict['steps'] + 1
                if args.ngpus_per_node > 1:
                    flow_model.module.load_state_dict(ckpt_state_dict['flow_model'])
                else:
                    flow_model.load_state_dict(ckpt_state_dict['flow_model'])
                optimizer_flow.load_state_dict(ckpt_state_dict['optimizer_flow'])
                lr_scheduler_f.load_state_dict(ckpt_state_dict['lr_scheduler_f'])
                if args.stage == 1:
                    codec_model.load_state_dict(ckpt_state_dict['codec_model'])
                logger.log_info(f"Resume from: {ckpt_file} at step {global_steps}")
            else:
                if args.stage == 1: codec_model.load_state_dict(ckpt_state_dict)

    warnings.filterwarnings("ignore", message=r".*stft with return_complex=False.*", category=UserWarning)

    train_data = args.train_wds.split(",")
    train_loader = create_webdataset(
        urls=train_data, batch_size=args.batch_size if args.stage == 1 else args.flow.batch_size, 
        sample_rate=args.sample_rate, max_audio_length=args.segment_size / args.sample_rate,
        num_workers=args.num_workers, training=True, resample=True, tar_shuffle=30 if args.stage == 1 else 16,
        audio_norm_scale=args.audio_norm_scale
    ).with_epoch(args.steps_per_epoch)
    
    valid_data = args.valid_wds.split(",")
    valid_loader = create_webdataset(
        urls=valid_data, sample_rate=args.sample_rate, audio_norm_scale=args.audio_norm_scale,
        num_workers=1, batch_size=1, training=False, use_fixed_length=False,
    )

    train(args, device, codec_model, flow_model, utmos_model, perceptual_loss_fn, 
          train_loader, valid_loader, optimizer_flow, lr_scheduler_f, logger, global_steps)


def train(args, device, codec_model, flow_model, utmos_model, perceptual_loss_fn, 
          train_loader, valid_loader, optimizer_flow, lr_scheduler_f, logger, global_steps):
    
    target_bandwidths = args.generator.config.target_bandwidths
    nq = args.nq
    num_epoches = args.num_epoches if args.stage == 1 else args.flow.num_epoches
    static_cache = {"initialized": False, "per_sample": {}}
    
    for epoch in range(max(0, args.last_epoch), num_epoches):
        logger.log_info(f"{'='*10} Epoch: {epoch}, Step: {global_steps} {'='*10}")

        if args.distributed and hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        for i, batch in enumerate(train_loader):
            step_start = time.time()
            (audio, _), _, _ = batch
            audio = to_device(audio, device, non_blocking=True).unsqueeze(1)

            bw_idx = len(target_bandwidths) - 1
            bw_idx_tensor = torch.tensor([bw_idx], device=device)
            if args.distributed: dist.broadcast(bw_idx_tensor.data, src=0)
            bw = target_bandwidths[int(bw_idx_tensor[0].item())]
            
            optimizer_flow.zero_grad()
            with torch.no_grad():
                codes, quantized_first, ecoded = codec_model.encode(audio, target_bw=bw, flow_vq=True, cond_nq=nq)
            
            quantized_first = quantized_first.transpose(1, 2)
            ecoded = ecoded.transpose(1, 2)
            batch_size, seq_len, _ = ecoded.shape
            features_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)

            flow_module = flow_model.module if args.ngpus_per_node > 1 else flow_model
            
            if args.stage == 1:
                noise = torch.randn_like(ecoded)
                t = torch.rand(batch_size, 1, 1, device=device)
                loss = flow_model(
                    tokens=quantized_first, features=ecoded, features_lens=features_lens, 
                    noise=noise, t=t, condition_drop_ratio=args.flow.condition_drop_ratio, logger=logger
                )
                clip_val = 2.0
            else:
                e_hat = flow_module.crp_generate(tokens=quantized_first, features_lens=features_lens, num_step=args.crp_n_steps, t_shift=1.0)
                s_hat = decode_latent_to_waveform(codec_model, e_hat)
                with torch.no_grad():
                    s_ref = decode_latent_to_waveform(codec_model, ecoded)
                    
                min_len = min(s_hat.shape[-1], s_ref.shape[-1])
                audio_loss, loss_detail = perceptual_loss_fn(s_hat[..., :min_len], s_ref[..., :min_len])

                feat_mse, feat_cos = torch.tensor(0., device=device), torch.tensor(0., device=device)
                if args.feat_mse_weight > 0:
                    feat_mse = F.mse_loss(e_hat, ecoded)
                    audio_loss += args.feat_mse_weight * feat_mse
                if args.feat_cos_weight > 0:
                    cos_sim = F.cosine_similarity(e_hat, ecoded, dim=-1).mean()
                    feat_cos = cos_sim
                    audio_loss += args.feat_cos_weight * (1.0 - cos_sim)
                loss = audio_loss
                clip_val = 10.0

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(flow_model.parameters(), clip_val)
            optimizer_flow.step()
            
            if args.stage == 1:
                lr_scheduler_f.step_batch(global_steps)
                
            step_time = time.time() - step_start
            global_steps += 1

            if logger.is_primary:
                if global_steps % args.print_freq == 0:
                    if args.stage == 1:
                        logger.log_info(f"[CFM] epoch: {epoch}, steps: {global_steps}, time: {step_time:.3f}s, loss: {loss.item():.4f}")
                    else:
                        detail_str = ", ".join(f"{k}={v:.4f}" for k, v in loss_detail.items())
                        logger.log_info(f"[CRP] epoch: {epoch}, steps: {global_steps}, time: {step_time:.3f}s, loss: {loss.item():.4f}, grad_norm: {grad_norm.item():.4f}, [{detail_str}]")

                if global_steps % args.summary_interval == 0:
                    cur_lr = lr_scheduler_f.get_last_lr()[0]
                    prefix = 'cfm' if args.stage == 1 else 'crp'
                    logger.tb_writer.add_scalar(f'{prefix}/lr', cur_lr, global_steps)
                    logger.tb_writer.add_scalar(f'{prefix}/loss', loss.item(), global_steps)
                    if args.stage == 2:
                        for k, v in loss_detail.items():
                            logger.tb_writer.add_scalar(f'{prefix}/{k}', v.item(), global_steps)

                if global_steps % args.checkpoint_interval == 0 and global_steps != 0:
                    save_checkpoint(
                        f"{args.model_ckpt_dir}/ckpt_{global_steps:08d}.pth",
                        {
                            'codec_model': codec_model.state_dict(),
                            'flow_model': (flow_model.module if args.ngpus_per_node > 1 else flow_model).state_dict(),
                            'optimizer_flow': optimizer_flow.state_dict(),
                            'lr_scheduler_f': lr_scheduler_f.state_dict(),
                            'epoch': epoch,
                            'steps': global_steps,
                        },
                        num_ckpt_keep=args.num_ckpt_keep
                    )

            # Validation
            val_interval = args.validation_interval if hasattr(args, 'validation_interval') else 500
            if global_steps % val_interval == 0:
                codec_model.eval()
                flow_model.eval()
                current_flow_sums = {"utmos": 0, "pesq": 0, "stoi": 0, "diff": 0, "diff_q1": 0, "count": 0}
                if not static_cache["initialized"]:
                    static_sums = {"raw": 0, "x": 0, "x05": 0, "px": 0, "px05": 0, "sx": 0, "sx05": 0}
                
                with torch.no_grad():
                    val_count = 0
                    for j, val_batch in enumerate(valid_loader):
                        if val_count >= args.val_batch_limit: break
                        
                        (audio_val, _), _, _ = val_batch
                        y = to_device(audio_val, device, non_blocking=True).unsqueeze(1)
                        audio_time = to_float(torch.tensor([audio_val.size(-1)]).to(device) / args.sample_rate)
                        n_tt = args.flow.n_steps if hasattr(args.flow, 'n_steps') else 10
                        
                        s_time = time.time()
                        codes, quantized_first_v, ecoded_v = codec_model.encode(y, target_bw=target_bandwidths[-1], flow_vq=True, cond_nq=nq)
                        quantized_first_v = quantized_first_v.transpose(1, 2)
                        ecoded_v = ecoded_v.transpose(1, 2)
                        
                        features_lens_v = torch.full((quantized_first_v.shape[0],), quantized_first_v.shape[1], dtype=torch.long, device=device)
                        quantized_hat, _, _, _ = flow_module.sample(tokens=quantized_first_v, features_lens=features_lens_v, num_step=n_tt)
                        
                        y_hat = decode_latent_to_waveform(codec_model, quantized_hat)
                        sy_time = time.time() - s_time

                        diff = F.mse_loss(quantized_hat, ecoded_v, reduction="none")
                        diff_q1 = F.mse_loss(quantized_first_v, ecoded_v, reduction="none")

                        if not static_cache["initialized"]:
                            y_hat_ = codec_model.decode(codes)
                            y_hat_05 = codec_model.decode(codec_model.encode(y, target_bw=0.5*nq))

                            score_raw = to_float(utmos_model.score_files(y))
                            score_x = to_float(utmos_model.score_files(y_hat_))
                            score_x_05 = to_float(utmos_model.score_files(y_hat_05))
                            pesq_x, stoi_x = calculate_metrics(y, y_hat_, args.sample_rate)
                            pesq_x_05, stoi_x_05 = calculate_metrics(y, y_hat_05, args.sample_rate)
                            
                            static_sums["raw"] += score_raw
                            static_sums["x"] += score_x
                            static_sums["x05"] += score_x_05
                            static_sums["px"] += pesq_x
                            static_sums["px05"] += pesq_x_05
                            static_sums["sx"] += stoi_x
                            static_sums["sx05"] += stoi_x_05

                            static_cache["per_sample"] = {
                                "raw": score_raw, "x": score_x, "x05": score_x_05, "px": pesq_x, "px05": pesq_x_05, "sx": stoi_x, "sx05": stoi_x_05
                            }
                            
                            if logger.is_primary and j == 0:
                                logger.tb_writer.add_audio("Audio/Raw", prepare_audio(y), global_steps, sample_rate=16000)
                                logger.tb_writer.add_audio("Audio/Xcodec", prepare_audio(y_hat_), global_steps, sample_rate=16000)

                        score_flow = to_float(utmos_model.score_files(y_hat))
                        pesq_flow, stoi_flow = calculate_metrics(y, y_hat, args.sample_rate)

                        current_flow_sums["utmos"] += score_flow
                        current_flow_sums["pesq"] += pesq_flow
                        current_flow_sums["stoi"] += stoi_flow
                        current_flow_sums["diff"] += diff.mean()
                        current_flow_sums["diff_q1"] += diff_q1.mean()
                        current_flow_sums["count"] += 1
                        
                        if logger.is_primary and j == 0:
                            logger.tb_writer.add_audio("Audio/Flow", prepare_audio(y_hat), global_steps, sample_rate=16000)

                        if logger.is_primary:
                            rtf = float(sy_time) / max(float(audio_time), 1e-9)
                            s = static_cache["per_sample"]
                            logger.log_info(
                                f"[Val] synth={sy_time:.3f}s, audio={audio_time:.3f}s, rtf={rtf:.3f}, flow_steps={n_tt}\n"
                                f"  [utmos] raw:{s.get('raw',0):.3f} | f:{score_flow:.3f} | x(4.0):{s.get('x',0):.3f} | x(0.5):{s.get('x05',0):.3f}\n"
                                f"  [pesq]  f:{pesq_flow:.3f} | x(4.0):{s.get('px',0):.3f} | x(0.5):{s.get('px05',0):.3f}\n"
                                f"  [stoi]  f:{stoi_flow:.3f} | x(4.0):{s.get('sx',0):.3f} | x(0.5):{s.get('sx05',0):.3f}\n"
                                f"  diff: {diff.mean():.5f}, diff_q1: {diff_q1.mean():.5f}\n"
                            )
                        val_count += 1
                        
                    if logger.is_primary:
                        if not static_cache["initialized"]:
                            static_cache["avg"] = {k: v / current_flow_sums["count"] for k, v in static_sums.items()}
                            static_cache["initialized"] = True
                            
                flow_model.train()
                
        if args.stage == 1:
            lr_scheduler_f.step_epoch(epoch)
        else:
            lr_scheduler_f.step()

if __name__ == '__main__':
    main()