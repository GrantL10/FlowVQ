# FlowVQ

[![SLT 2026](https://img.shields.io/badge/SLT-2026-1f6feb.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/Code-GitHub-black.svg)](https://github.com/fsijphfsfhuiawe/FlowVQ)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34177-b31b1b.svg)](https://arxiv.org/abs/2612.34177)

**FlowVQ: A Flow-based Speech Quantification and Reconstruction Method for Neural Codec in Speech Communication**

*IEEE Spoken Language Technology Workshop (SLT) 2026*

Paper: coming soon · Audio demo: coming soon (`assets/demo_page`) · Model weights: coming soon (`assets/ckpt/zip_ckpts_crp/ckpt_00024000.pth`)

## Overview

In speech communication, there is a longstanding trade-off between low bitrates and high speech quality. Mainstream neural speech codecs heavily rely on residual vector quantization (RVQ), whose stage-wise nearest-neighbor assignment inherently leads to inefficient bandwidth utilization and cumulative quantization errors.

FlowVQ is a **generative feature-space quantization** strategy that replaces the multi-layer RVQ hierarchy with the synergy of a **single-layer codebook** and **conditional flow matching (CFM)**:

- A **Zipformer-based vector field estimator** is conditioned only on the discrete primary vectors $Q_1$ and reconstructs the speech feature from them;
- The estimator is optimized via **masking strategies** and **multi-domain fine-tuning** to minimize generation mismatch and ensure high acoustic fidelity;
- FlowVQ serves as a **plug-and-play enhancement module** that seamlessly integrates into existing pretrained backbones, such as **X-Codec** and **DAC**, without codec retraining.

Most notably, at an ultra-low bitrate of just **0.5 kbps**, FlowVQ\_X-Codec achieves a **UTMOS of 4.1804**, surpassing both the 4 kbps full-RVQ baseline and even the ground-truth audio in perceptual listening quality.

<p align="center">
  <img src="assets/pictures/framework.png" alt="FlowVQ framework" width="95%"/>
</p>

> **Overview of the proposed FlowVQ.** Mustard yellow arrows highlight the conventional codec pipeline, while orange-red lines represent FlowVQ (shared operations are in gray). The receiver of FlowVQ exclusively utilizes the primary indices $Q_1$ for dequantization, bypassing subsequent RVQ layers.

## Installation

```bash
pip install -r requirements.txt
```

For evaluation, download the UTMOS22 strong checkpoint (see [UTMOS22](https://github.com/sarulab-speech/UTMOS22)) and set its path to `eval.Utmos.model_path` in [`config/eval.yaml`](config/eval.yaml).

## Checkpoints

| Model | Bitrate | Checkpoint |
| :--- | :---: | :--- |
| FlowVQ\_X-Codec | 0.5 kbps | `assets/ckpt/zip_ckpts_crp/ckpt_00024000.pth` |

The checkpoint bundles the frozen X-Codec backbone and the FlowVQ estimator. Streamlining the base Zipformer yields a compact 191M-parameter overall architecture.

## Inference

The inference script evaluates on the LibriSpeech `test-clean` subset:

```bash
python inference.py \
    --resume_path assets/ckpt/zip_ckpts_crp/ckpt_00024000.pth \
    --data_root data/LibriSpeech/wav/test-clean \
    --bw 0.5
```

During inference, the model employs a 15-step Euler ODE solver with a classifier-free guidance scale of 0.5. Reconstructed audio and per-utterance metrics (UTMOS, PESQ, STOI, etc.) are saved next to the checkpoint directory.

## Training

Training proceeds in two stages: **CFM training** and **CRP (Correcting the Reverse Process) fine-tuning**.

```bash
# Stage 1: CFM training
torchrun --nproc_per_node=8 train.py --stage 1 \
    --basic_model_config config/codec_16k_6kbps_v3_vqdp.yaml \
    --flow_config config/v4_zipformer/zipformer_191.yaml \
    --train_wds "data/train/shard-{000000..000000}.tar" \
    --valid_wds data/valid/shard-000000.tar.gz \
    --log_dir ckpt/flowvq_cfm

# Stage 2: CRP fine-tuning
torchrun --nproc_per_node=8 train.py --stage 2 \
    --basic_model_config config/codec_16k_6kbps_v3_vqdp.yaml \
    --flow_config config/v4_zipformer/zipformer_crp_audio.yaml \
    --pretrained_ckpt ckpt/flowvq_cfm/model_ckpts/ckpt_XXXXXX.pth
```

Stage-1 training uses ScaledAdam with an Eden scheduler and dynamic batching; CRP fine-tuning uses AdamW with an exponential decay scheduler and writes to `<stage-1 dir>_crp`. Training data (~1,600 hours) is curated primarily from LibriSpeech and the 2022 Deep Noise Suppression Challenge, together with supplemental public corpora (VCTK, Hi-Fi TTS, LJSpeech), all resampled to 16 kHz and packed as WebDataset shards.

## Results

### Main Results

Objective performances on LibriSpeech test set and Seed-TTS-Eval dataset. For both X-Codec and DAC, `_prime` and `_full` indicate decoding via the single primary codebook and all codebooks, respectively. ↑ / ↓ indicates higher / lower is better.

| Model | Bitrate (kbps) | UTMOS↑ | DNSMOS↑ | PESQ↑ | STOI↑ | fwSNR (dB)↑ | WARP-Q↓ | SECS↑ | WER (%)↓ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ground Truth | - | 3.9224 | 3.5574 | - | - | - | - | - | - |
| Encodec | 1 | 2.3707 | 3.4128 | 1.5474 | 0.8270 | 8.4522 | 2.7186 | 0.5539 | 18.4060 |
| Ticodec | 0.5 | 3.0531 | 3.6661 | 1.5131 | 0.8250 | 7.9529 | 2.6510 | 0.5766 | 15.6048 |
| X-Codec\_full | 4 | 4.0084 | 3.6597 | 2.6872 | 0.8806 | 10.5735 | 1.8368 | 0.9396 | 2.8603 |
| X-Codec\_prime | 0.5 | 3.7730 | 3.6508 | 1.6523 | 0.8304 | 8.4715 | 2.4601 | 0.6119 | 4.4429 |
| **FlowVQ\_X-Codec** | 0.5 | 4.1804 | 3.6777 | 1.8305 | 0.8485 | 8.8788 | 2.3032 | 0.7004 | 4.1417 |
| DAC\_full | 6 | 3.8535 | 3.6069 | 3.0366 | 0.9721 | 14.1675 | 1.4464 | 0.9639 | 2.7163 |
| DAC\_prime | 0.5 | 1.2886 | 2.2231 | 1.2213 | 0.7351 | 6.3997 | 2.8067 | 0.3332 | 16.0839 |
| **FlowVQ\_DAC** | 0.5 | 2.4153 | 3.2728 | 1.3275 | 0.7743 | 7.6642 | 2.5264 | 0.5616 | 12.5330 |

Replacing deep hierarchical quantization with feature-space generative refinement yields superior comprehensive performance and perceptual quality at ultra-low bitrates. While generative codecs inherently trade exact waveform matching (e.g., PESQ, SECS) for perceptual naturalness, FlowVQ effectively mitigates this perception-distortion trade-off at equivalent ultra-low bitrates, drastically reducing WER from 18.41% (Encodec) to 4.14% while consistently improving speaker similarity over the prime baselines.

### Ablation on the Target Dropout Ratio

Comparison of different dropout ratios evaluated on the LibriSpeech and Seed-TTS-Eval datasets. The bolded numbers represent the best average scores across datasets. All metrics are derived from models after the first-stage training.

| Ratio | Dataset | UTMOS↑ | DNSMOS↑ | PESQ↑ | STOI↑ | fwSNR (dB)↑ | WARP-Q↓ | SECS↑ | WER (%)↓ |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5 (selected)** | Avg. | **4.0663** | 3.6764 | **1.6358** | **0.8323** | 7.9657 | **2.3920** | **0.6022** | **4.5003** |
| | LibriSpeech | 4.1451 | 3.7054 | 1.6933 | 0.8385 | 8.1923 | 2.3296 | 0.6211 | 4.3937 |
| | Seed-TTS | 3.8772 | 3.6069 | 1.4979 | 0.8174 | 7.4221 | 2.5417 | 0.5569 | 4.7569 |
| 0.2 | Avg. | 4.0657 | **3.6851** | 1.5943 | 0.8293 | **8.0338** | 2.4290 | 0.5897 | 4.5175 |
| | LibriSpeech | 4.1440 | 3.7145 | 1.6519 | 0.8356 | 8.2876 | 2.3644 | 0.6179 | 4.5377 |
| | Seed-TTS | 3.8779 | 3.6146 | 1.4560 | 0.8141 | 7.4251 | 2.5841 | 0.5222 | 4.4688 |
| 0.8 | Avg. | 4.0336 | 3.6661 | 1.5992 | 0.8279 | 7.9130 | 2.4096 | 0.5947 | 4.5343 |
| | LibriSpeech | 4.1332 | 3.7001 | 1.6597 | 0.8350 | 8.1683 | 2.3417 | 0.6178 | 4.4205 |
| | Seed-TTS | 3.7948 | 3.5846 | 1.4541 | 0.8110 | 7.3004 | 2.5725 | 0.5392 | 4.8083 |

A dropout ratio of 0.5 achieves the most robust overall performance, securing optimal average scores across the majority of perceptual and objective metrics; an excessive ratio (0.8) destabilizes the generative trajectory, while a lower ratio (0.2) risks over-reliance on local residual features.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `assets/ckpt/` | Released model checkpoints |
| `assets/pictures/` | Figures |
| `assets/demo_page/` | Audio demo page (static webpage) |
| `config/` | Codec config, eval config, and flow estimator configs (`config/v4_zipformer/`) |
| `est_zipformer_like/` | Zipformer-based vector field estimator (the FlowVQ module) |
| `quantization/` | Vector quantization and codebook implementations |
| `models/`, `modules/` | Codec backbone and network modules |
| `losses/` | CFM loss and CRP feature/audio-space losses |
| `dataloaders/` | WebDataset data loading |
| `utils/`, `distributed/` | Utilities and distributed training helpers |
| `descriptaudiocodec/` | DAC backbone |
| `train.py` | Two-stage training (CFM training / CRP fine-tuning) |
| `inference.py` | LibriSpeech `test-clean` evaluation |

## Acknowledgement

This codebase is built upon [X-Codec](https://github.com/zhenye234/xcodec), [DAC](https://github.com/descriptinc/descript-audio-codec), and [ZipVoice](https://github.com/XiaomiMiLab/ZipVoice).

## Citation

```bibtex
@inproceedings{liao2026flowvq,
  title={FlowVQ: A Flow-based Speech Quantification and Reconstruction Method for Neural Codec in Speech Communication},
  author={Liao, Yifan and Li, Gang and Liu, Chenyu and Sun, Xingwei and Niu, Yadong and Dinkel, Heinrich and Yang, Yuhong and Tu, Weiping and Luan, Jian},
  booktitle={IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
@misc{liao2026flowvqflowbasedspeechquantification,
      title={FlowVQ: A Flow-based Speech Quantification and Reconstruction Method for Neural Codec in Speech Communication}, 
      author={Yifan Liao and Gang Li and Chenyu Liu and Xingwei Sun and Yadong Niu and Heinrich Dinkel and Yuhong Yang and Weiping Tu and Jian Luan},
      year={2026},
      eprint={2612.34177},
      archivePrefix={arXiv},
      primaryClass={eess.AS},
      url={https://arxiv.org/abs/2612.34177}, 
}
```

## License

MIT
