import argparse
import os
import sys
import time
from pathlib import Path
import typing as tp

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from omegaconf import OmegaConf

from models.soundstream_semantic import SoundStream
from utils.utils import calculate_metrics, to_float, cal_model_size
from utils.eval_utils import MetricsCSVLogger_raw, compute_eval_metrics
from losses.perceptual_loss import MelSpectrogramLoss, MultiScaleSTFTLoss
from est_zipformer_like.eval.mos.utmos import UTMOSScore_

os.environ["ORT_DISABLE_CPU_AFFINITY"] = "1"
os.environ["ORT_NUM_THREADS"] = "8"
os.environ["ORT_DISABLE_INTRA_OP_THREAD_AFFINITY"] = "1"

def build_codec_model(config):
    return eval(config.generator.name)(**config.generator.config)

def build_utmos_model(config):
    return UTMOSScore_(config.eval.Utmos.model_path, config.sample_rate)

def save_flow_audio(
    wav_f: torch.Tensor,
    path: tp.Union[Path, str],
    sample_rate: int,
    rescale: bool = False
):
    limit = 0.99
    mx_f = wav_f.abs().max()

    if rescale:
        wav_f = wav_f * min(limit / mx_f, 1)
    else:
        wav_f = wav_f.clamp(-limit, limit)

    path = Path(path)
    path_f = path.with_name(f"{path.stem}-flow.wav")

    print(f"\nSaved flow audio to: {path_f}")
    torchaudio.save(
        path_f,
        wav_f,
        sample_rate=sample_rate,
        encoding='PCM_S',
        bits_per_sample=16
    )

def build_fvq_model(config):
    model_fvq = eval(config.name)(**config.config)
    return model_fvq

def process_audio_list(name, input_file, output_file, rescale, args, config, soundstream, flow_model, utmos_model, scale_factor=7.0):
    with torch.no_grad():
        wav = input_file
        sr = soundstream.sample_rate
        if wav.size(0) > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != soundstream.sample_rate:
            wav = torchaudio.transforms.Resample(sr, soundstream.sample_rate)(wav)
        if config.audio_norm_scale < 1.0:
            wav = wav * config.audio_norm_scale
        wav = wav.unsqueeze(1).cuda()
        
        n_tt = config.flow.n_steps
        nq = config.nq
        print(f"n_timesteps: {n_tt}")
        print(f"n_quantizers: {nq}")
        
        s_time = time.time()
        codes, quantized_first, ecoded = soundstream.encode(wav, target_bw=args.bw, flow_vq=True, cond_nq=nq)
        quantized_first = quantized_first.transpose(1, 2)
        batch_size, seq_len, _ = quantized_first.shape
        features_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=quantized_first.device)

        quantized_hat, _, _, _ = flow_model.sample(tokens=quantized_first, features_lens=features_lens, num_step=n_tt)
        quantized_acoustic = soundstream.fc_post2(quantized_hat).transpose(1, 2)
        y_hat = soundstream.decoder_2(quantized_acoustic)
        
        wav_len = min(wav.shape[-1], y_hat.shape[-1])
        wav = wav[:, :, :wav_len]
        y_hat = y_hat[:, :, :wav_len]
        sy_time = time.time() - s_time

        ecoded = ecoded.transpose(1, 2)
        diff = F.mse_loss(quantized_hat, ecoded, reduction="none")
        rtf = sy_time / (wav_len / soundstream.sample_rate)
        print(f"RTF: {rtf:.3f}, Flow steps: {n_tt}, Diff: {diff.mean().item():.6f}")

        mel_l = MelSpectrogramLoss()
        stft_l = MultiScaleSTFTLoss()
        mel_flow = mel_l(wav, y_hat).detach().cpu().item()
        stft_flow = stft_l(wav, y_hat).detach().cpu().item()
        
        score_raw = to_float(utmos_model.score_files(wav))
        score_flow = to_float(utmos_model.score_files(y_hat))
        pesq_flow, stoi_flow = calculate_metrics(wav, y_hat, config.sample_rate)

        y_f = y_hat.detach().cpu().squeeze(0)
        save_flow_audio(y_f, output_file, soundstream.sample_rate, rescale=rescale)

    return (
        score_raw, score_flow, 0.0, 0.0,
        pesq_flow, stoi_flow, 0.0, 0.0, 0.0, 0.0,
        mel_flow, 0.0, 0.0,
        stft_flow, 0.0, 0.0,
        rtf
    )

class LibriSpeechDataset(Dataset):
    def __init__(self, root_dir, target_sr=16000):
        self.root_dir = Path(root_dir)
        self.target_sr = target_sr
        self.files = sorted(self.root_dir.rglob("*.flac"))
        print(f"Found {len(self.files)} samples from LibriSpeech: {self.root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        audio, sr = torchaudio.load(str(file_path))
        
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            audio = torchaudio.transforms.Resample(sr, self.target_sr)(audio)
        audio = audio.squeeze(0)
        
        return (audio, audio.shape[-1]), "", file_path.stem

def main():
    parser = argparse.ArgumentParser(description='High fidelity neural audio codec evaluation for LibriSpeech.')
    parser.add_argument('--input', type=Path, default='test_audio/speech_en.flac', help='Input audio file.')
    parser.add_argument('--output', type=Path, default=None, help='Output audio directory.')
    parser.add_argument('--resume_path', type=Path, required=True, help='Path to model checkpoint (relative).')
    parser.add_argument('-r', '--rescale', action='store_true', help='Rescale output to avoid clipping.')
    parser.add_argument('-b', '--bw', type=float, default=4.0, help='Target bandwidth.')
    parser.add_argument('--nq', type=int, default=1, help='Number of quantizers for flow VQ.')
    parser.add_argument('--scale_factor', type=float, default=7.0)
    parser.add_argument('--data_root', type=Path, default='data/LibriSpeech/wav/test-clean', help='Root dir of LibriSpeech test-clean flac files.')
    args = parser.parse_args()

    if args.output is None:
        args.output = args.resume_path.parents[1] / "out_libri"
        
    p_c = args.output.with_name(args.output.name + "_clean")
    p_c.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    config_dir_path = os.path.dirname(str(args.resume_path))
    config_path = os.path.join(os.path.dirname(config_dir_path), 'config.yaml')
    if not os.path.isfile(config_path):
        sys.exit(f"Error: {config_path} file does not exist.")
        
    config_path_fvq = "config/v4_zipformer/zipformer_191.yaml"
    
    config = OmegaConf.load(config_path)
    config_fvq = OmegaConf.load(config_path_fvq)
    
    soundstream = build_codec_model(config)
    parameter_dict = torch.load(args.resume_path, map_location='cpu')

    soundstream.load_state_dict(parameter_dict['codec_model'])
    soundstream = soundstream.cuda()
    soundstream.eval()

    flow_model = build_fvq_model(config_fvq)
    flow_model.load_state_dict(parameter_dict['flow_model'])
    flow_model = flow_model.cuda()
    flow_model.eval()

    utmos_model = build_utmos_model(config)
    utmos_model.model.cuda()
    utmos_model.model.eval()

    print(f"\n{'='*10} Info {'='*10}")
    print(args)
    print(cal_model_size(flow_model, 'flow-model'))
    print(f"\nnq: {config.nq}")

    audio_root = args.data_root
    if not audio_root.is_dir():
        sys.exit(f"Error: LibriSpeech test-clean dir not found: {audio_root}")
    test_dataset = LibriSpeechDataset(audio_root, target_sr=16000)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )

    metric_dir = args.resume_path.parents[1] / "librispeech_metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricsCSVLogger_raw(out_dir=metric_dir, ckpt=str(args.resume_path), save_every=10)

    for j, batch in enumerate(test_loader):
        (audio, _), _, filename = batch
        clean = audio
        clean_name = filename[0]
        
        path_c = (Path(p_c) / clean_name).with_suffix('.wav')
        torchaudio.save(str(path_c), clean, 16000, encoding='PCM_S', bits_per_sample=16)

        (
            score_raw, score_flow, score_x, score_x_05,
            pesq_flow, stoi_flow, pesq_x, stoi_x, pesq_x_05, stoi_x_05,
            mel_flow, mel_x, mel_x_05,
            stft_flow, stft_x, stft_x_05,
            rtf
        ) = process_audio_list(clean_name, clean, str(path_c), args.rescale, args, config, soundstream, flow_model, utmos_model, scale_factor=args.scale_factor)
        
        metrics = compute_eval_metrics(
            pesq_flow=pesq_flow, stoi_flow=stoi_flow,
            pesq_x=pesq_x, stoi_x=stoi_x,
            pesq_x_05=pesq_x_05, stoi_x_05=stoi_x_05,
            score_raw=score_raw, score_flow=score_flow,
            score_x=score_x, score_x_05=score_x_05,
            mel_flow=mel_flow, mel_x=mel_x, mel_x_05=mel_x_05,
            stft_flow=stft_flow, stft_x=stft_x, stft_x_05=stft_x_05,
            sample_rate=config.sample_rate, rtf=rtf
        )
        logger.add(clean_name=clean_name, metrics=metrics)

    logger.finalize()
    print("Saved metrics to:", logger.summary_path)

if __name__ == '__main__':
    main()