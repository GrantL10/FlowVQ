# Copyright    2024    Xiaomi Corp.        (authors:  Wei Kang
#                                                     Han Zhu)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .modules.solver import EulerSolver, EulerSolverCRP
from .modules.zipformer import TTSZipformer
from ..utils.common import (
    condition_time_mask,
    get_tokens_index,
    make_pad_mask,
    pad_labels,
    prepare_avg_tokens_durations,
)
from utils.utils import Logger


class ZipVoice(nn.Module):
    """The ZipVoice model."""
    def __init__(
        self,
        fm_decoder_downsampling_factor: List[int] = [1, 2, 4, 2, 1],
        fm_decoder_num_layers: List[int] = [2, 2, 4, 4, 4],
        fm_decoder_cnn_module_kernel: List[int] = [31, 15, 7, 15, 31],
        fm_decoder_feedforward_dim: int = 1536,
        fm_decoder_num_heads: int = 16,
        fm_decoder_dim: int = 1024,
        text_encoder_num_layers: int = 4,
        text_encoder_feedforward_dim: int = 1536,
        text_encoder_cnn_module_kernel: int = 9,
        text_encoder_num_heads: int = 16,
        text_encoder_dim: int = 1024,
        query_head_dim: int = 64,
        value_head_dim: int = 12,
        pos_head_dim: int = 4,
        pos_dim: int = 48,
        time_embed_dim: int = 1024,
        text_embed_dim: int = 1024,
        feat_dim: int = 1024,
        vocab_size: int = 1024,
        pad_id: int = 0,
    ):
        super().__init__()

        self.fm_decoder = TTSZipformer(
            in_dim=feat_dim * 3,
            out_dim=feat_dim,
            downsampling_factor=fm_decoder_downsampling_factor,
            num_encoder_layers=fm_decoder_num_layers,
            cnn_module_kernel=fm_decoder_cnn_module_kernel,
            encoder_dim=fm_decoder_dim,
            feedforward_dim=fm_decoder_feedforward_dim,
            num_heads=fm_decoder_num_heads,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            value_head_dim=value_head_dim,
            pos_dim=pos_dim,
            use_time_embed=True,
            time_embed_dim=time_embed_dim,
        )

        self.text_encoder = TTSZipformer(
            in_dim=text_embed_dim,
            out_dim=feat_dim,
            downsampling_factor=1,
            num_encoder_layers=text_encoder_num_layers,
            cnn_module_kernel=text_encoder_cnn_module_kernel,
            encoder_dim=text_encoder_dim,
            feedforward_dim=text_encoder_feedforward_dim,
            num_heads=text_encoder_num_heads,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            value_head_dim=value_head_dim,
            pos_dim=pos_dim,
            use_time_embed=False,
        )

        self.feat_dim = feat_dim
        self.text_embed_dim = text_embed_dim
        self.pad_id = pad_id

        self.linear = nn.Linear(vocab_size, text_embed_dim)
        self.solver = EulerSolver(self, func_name="forward_fm_decoder")
        self.solver_crp = EulerSolverCRP(self, func_name="forward_fm_decoder")

    # Flow-Matching decoder forward: Receives timestep t, noisy features xt, concatenates with text and speech prompts, and predicts velocity.
    def forward_fm_decoder(
        self,
        t: torch.Tensor,
        xt: torch.Tensor,
        text_condition: torch.Tensor,
        speech_condition: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        guidance_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        xt = torch.cat([xt, text_condition, speech_condition], dim=2)

        assert t.dim() in (0, 3)
        while t.dim() > 1 and t.size(-1) == 1:
            t = t.squeeze(-1)
        if t.dim() == 0:
            t = t.repeat(xt.shape[0])

        if guidance_scale is not None:
            while guidance_scale.dim() > 1 and guidance_scale.size(-1) == 1:
                guidance_scale = guidance_scale.squeeze(-1)
            if guidance_scale.dim() == 0:
                guidance_scale = guidance_scale.repeat(xt.shape[0])

            vt = self.fm_decoder(
                x=xt, t=t, padding_mask=padding_mask, guidance_scale=guidance_scale
            )
        else:
            vt = self.fm_decoder(x=xt, t=t, padding_mask=padding_mask)
        return vt

    def forward_text_embed(
        self,
        tokens: torch.Tensor,
    ):
        device = (
            self.device if isinstance(self, DDP) else next(self.parameters()).device
        )
        embed = self.linear(tokens) # (b, n, c) -> (b, n, text_embed_dim)

        tokens_lens = torch.tensor(
            [len(token) for token in tokens], dtype=torch.int64, device=device
        )
        tokens_padding_mask = make_pad_mask(tokens_lens, embed.shape[1])  # (b, n)

        embed = self.text_encoder(
            x=embed, t=None, padding_mask=tokens_padding_mask
        )  # x: (b, n, t...), mask: (b, n)
        return embed, tokens_padding_mask # (b, n, c), (b, n)

    
    def forward_text_condition(
        self,
        embed: torch.Tensor,         # (batch, token_seq_len, emb_dim).
        tokens_lens: torch.Tensor,   # (b,).
        features_lens: torch.Tensor, # (b,)
    ):
        num_frames = int(features_lens.max())
        padding_mask = make_pad_mask(features_lens, max_len=num_frames)  # (B, T)
        tokens_durations = prepare_avg_tokens_durations(features_lens, tokens_lens)
        tokens_index = get_tokens_index(tokens_durations, num_frames).to(
            embed.device
        )  # (B, T)
        text_condition = torch.gather(
            embed,
            dim=1,
            index=tokens_index.unsqueeze(-1).expand(
                embed.size(0), num_frames, embed.size(-1)
            ),
        )  # (B, T, F)
        return text_condition, padding_mask
    # (batch, feature_seq_len, emb_dim). (batch, feature_seq_len).

    def forward_text_inference_ratio_duration(
        self,
        tokens: torch.Tensor,
        prompt_tokens: List[List[int]],
        prompt_features_lens: torch.Tensor,
        speed: float,
    ):
        device = (
            self.device if isinstance(self, DDP) else next(self.parameters()).device
        )

        cat_tokens = [
            prompt_token + token for prompt_token, token in zip(prompt_tokens, tokens)
        ]

        prompt_tokens_lens = torch.tensor(
            [len(token) for token in prompt_tokens],
            dtype=torch.int64,
            device=device,
        )

        tokens_lens = torch.tensor(
            [len(token) for token in tokens],
            dtype=torch.int64,
            device=device,
        )

        cat_embed, cat_tokens_lens = self.forward_text_embed(cat_tokens)

        features_lens = prompt_features_lens + torch.ceil(
            (prompt_features_lens / prompt_tokens_lens * tokens_lens / speed)
        ).to(dtype=torch.int64)

        text_condition, padding_mask = self.forward_text_condition(
            cat_embed, cat_tokens_lens, features_lens
        )
        return text_condition, padding_mask

    def forward(
        self,
        tokens: torch.Tensor,             # cond          (b, n, c)
        features: torch.Tensor,           # target        (b, n, c)
        features_lens: torch.Tensor,      # target lens   (b,)
        noise: torch.Tensor,              # initial noise
        t: torch.Tensor,                  # time step
        condition_drop_ratio: float = 0.0,
        logger: Logger = None
    ) -> torch.Tensor:
        text_condition, padding_mask = self.forward_text_embed(tokens)
        # (b, n, c), (b, n)
        batch_size, max_len, _ = features.shape
        mid_points = (features_lens / 2).long()
        idx = torch.arange(max_len, device=features.device).unsqueeze(0).expand(batch_size, max_len)
        first_half_mask = idx < mid_points.unsqueeze(1)
        second_half_mask = idx >= mid_points.unsqueeze(1)

        rand_probs = torch.rand(batch_size, 1, device=features.device)
        speech_condition_mask = torch.where(rand_probs < 0.55, first_half_mask, second_half_mask)

        speech_condition = torch.where(speech_condition_mask.unsqueeze(-1), 0, features)

        if condition_drop_ratio > 0.0:
            drop_mask = (
                torch.rand(text_condition.size(0), 1, 1).to(text_condition.device)
                > condition_drop_ratio
            )
            speech_condition = speech_condition * drop_mask 
        xt = features * t + noise * (1 - t)
        ut = features - noise  # (B, T, F)
        vt = self.forward_fm_decoder(
            t=t,
            xt=xt,
            text_condition=text_condition,
            speech_condition=speech_condition,
            padding_mask=padding_mask,
        )
        loss_mask = speech_condition_mask & (~padding_mask)
        fm_loss = torch.mean((vt[loss_mask] - ut[loss_mask]) ** 2)
        return fm_loss

    def sample(
        self,
        tokens: torch.Tensor,
        features_lens: Optional[torch.Tensor],
        prompt_tokens: List[List[int]] = None,
        prompt_features: torch.Tensor = None,
        prompt_features_lens: torch.Tensor = None,
        speed: float = 1.0,
        t_shift: float = 1.0,
        duration: str = "real",
        num_step: int = 5,
        guidance_scale: float = 0.5,
        logger: Logger = None
    ) -> torch.Tensor:
        assert duration in ["real", "predict"]

        if duration == "predict":
            (
                text_condition,
                padding_mask,
            ) = self.forward_text_inference_ratio_duration(
                tokens=tokens,
                prompt_tokens=prompt_tokens,
                prompt_features_lens=prompt_features_lens,
                speed=speed,
            )
        else: # real
            assert features_lens is not None
            text_condition, padding_mask = self.forward_text_embed(
                tokens=tokens,
            )
        batch_size, num_frames, _ = text_condition.shape
        prompt_features_lens = torch.zeros(batch_size, device=text_condition.device, dtype=torch.long)
        
        speech_condition = torch.zeros_like(text_condition)

        x0 = torch.randn(
            batch_size,
            num_frames,
            text_condition.size(-1),
            device=text_condition.device,
        )

        x1 = self.solver.sample(
            x=x0,
            text_condition=text_condition,
            speech_condition=speech_condition,
            padding_mask=padding_mask,
            num_step=num_step,
            guidance_scale=guidance_scale,
            t_shift=t_shift,
        )
        x1_wo_prompt_lens = (~padding_mask).sum(-1) - prompt_features_lens
        x1_prompt = torch.zeros(
            x1.size(0), prompt_features_lens.max(), x1.size(2), device=x1.device
        )
        x1_wo_prompt = torch.zeros(
            x1.size(0), x1_wo_prompt_lens.max(), x1.size(2), device=x1.device
        )
        for i in range(x1.size(0)):
            x1_wo_prompt[i, : x1_wo_prompt_lens[i], :] = x1[
                i,
                prompt_features_lens[i] : prompt_features_lens[i]
                + x1_wo_prompt_lens[i],
            ]
            x1_prompt[i, : prompt_features_lens[i], :] = x1[
                i, : prompt_features_lens[i]
            ]

        return x1_wo_prompt, x1_wo_prompt_lens, x1_prompt, prompt_features_lens

    def crp_generate(
        self,
        tokens: torch.Tensor,
        features_lens: torch.Tensor,
        num_step: int = 10,
        guidance_scale: float = 0.5,
        t_shift: float = 1.0,
    ) -> torch.Tensor:
        """
        CRP generation: run ODE sampling with gradient only on the last step.
        Returns E_hat that can be decoded by frozen codec decoder for audio loss.

        Args:
            tokens: condition tokens (b, n, c) — Q1 from codec encoder.
            features_lens: valid sequence lengths (b,).
            num_step: number of ODE steps.
            guidance_scale: CFG guidance scale.
            t_shift: time shift parameter.

        Returns:
            E_hat: generated latent features (b, n, c) with gradient on last step.
        """
        text_condition, padding_mask = self.forward_text_embed(tokens)
        batch_size, num_frames, _ = text_condition.shape

        speech_condition = torch.zeros_like(text_condition)

        x0 = torch.randn(
            batch_size,
            num_frames,
            text_condition.size(-1),
            device=text_condition.device,
        )

        x1 = self.solver_crp.sample(
            x=x0,
            text_condition=text_condition,
            speech_condition=speech_condition,
            padding_mask=padding_mask,
            num_step=num_step,
            guidance_scale=guidance_scale,
            t_shift=t_shift,
        )

        return x1

    @torch.no_grad()
    def crp_generate_for_eval(
        self,
        tokens: torch.Tensor,
        features_lens: torch.Tensor,
        num_step: int = 10,
        guidance_scale: float = 0.5,
        t_shift: float = 1.0,
    ) -> tuple[torch.Tensor, list]:
        text_condition, padding_mask = self.forward_text_embed(tokens)
        batch_size, num_frames, _ = text_condition.shape

        speech_condition = torch.zeros_like(text_condition)

        x0 = torch.randn(
            batch_size,
            num_frames,
            text_condition.size(-1),
            device=text_condition.device,
        )

        x1, intermediates = self.solver_crp.sample_for_eval(
            x=x0,
            text_condition=text_condition,
            speech_condition=speech_condition,
            padding_mask=padding_mask,
            num_step=num_step,
            guidance_scale=guidance_scale,
            t_shift=t_shift,
        )

        return x1, intermediates
