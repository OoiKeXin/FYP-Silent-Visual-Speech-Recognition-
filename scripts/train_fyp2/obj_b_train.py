#!/usr/bin/env python3
# --- Repository path bootstrap ---
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT / "src", _REPO_ROOT / "vendor", _REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
# ---------------------------------
# -*- coding: utf-8 -*-
"""
Objective B: Scheduled Sampling vs Teacher Forcing
==================================================
This objective tests whether scheduled sampling reduces exposure bias in the
code-switching VSR decoder. Teacher forcing trains the decoder with ground-truth
previous tokens, while scheduled sampling gradually replaces some ground-truth
inputs with the model's own predictions.

Training modes controlled by --mode:
  - teacher_forcing: decoder always receives ground-truth previous tokens
  - scheduled_sampling: --ss_schedule selects either a fixed probability or a
    linear ramp from --ss_start_epoch to --ss_end_epoch

Both modes share the same architecture, dataset split, optimiser, validation
protocol, and FYP2 early-stopping rule so their CER results are directly
comparable.

Training protocol:
  - LRS2 pretrained encoder loaded when --resume is not used
  - Joint CTC + Attention loss
  - Validation reports overall CER and English / Mandarin / Mixed CER
  - Early stopping monitors validation loss
  - Default patience is --early_stopping_patience 5
  - For fair comparison, run with --epochs 100

Usage:
    python scripts/train_fyp2/obj_b_train.py --mode teacher_forcing --epochs 100
    python scripts/train_fyp2/obj_b_train.py --mode scheduled_sampling --epochs 100
    python scripts/train_fyp2/obj_b_train.py --mode scheduled_sampling --resume outputs/logs/fyp2/obj_b/result/objB_best_cer.pth
"""

import os
import json
import math
import random

import numpy as np
import torch
from argparse import ArgumentParser, Namespace
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from espnet.nets.beam_search import BeamSearch
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss
from espnet.nets.scorers.length_bonus import LengthBonus

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# â”€â”€ Argument Parsing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_args():
    parser = ArgumentParser(description="Objective B: Teacher-Forcing vs Scheduled Sampling for code-switching VSR")

    # Experiment mode
    parser.add_argument('--mode', type=str, default='scheduled_sampling',
                        choices=['teacher_forcing', 'scheduled_sampling'],
                        help="'teacher_forcing': pure TF baseline. "
                             "'scheduled_sampling': use the selected sampling schedule.")

    # Scheduled sampling schedule (only relevant when --mode scheduled_sampling)
    parser.add_argument('--ss_schedule', type=str, default='linear',
                        choices=['linear', 'fixed'],
                        help="'linear': ramp from 0 to --ss_max_prob. "
                             "'fixed': use --ss_max_prob from the first epoch.")
    parser.add_argument('--ss_start_epoch', type=int, default=1,
                        help="Epoch at which sampling probability starts rising above 0.")
    parser.add_argument('--ss_end_epoch',   type=int, default=20,
                        help="Epoch at which sampling probability reaches --ss_max_prob.")
    parser.add_argument('--ss_max_prob',    type=float, default=1.0,
                        help="Maximum scheduled-sampling probability. Default 1.0 runs fully scheduled sampling after the ramp.")

    # Paths
    parser.add_argument('--train_video_dir',  type=str, default=r"data/processed/CSLR/Final_Split\train\pt")
    parser.add_argument('--train_token_dir',  type=str, default=r"data/processed/CSLR/Final_Split\train\npz")
    parser.add_argument('--val_video_dir',    type=str, default=r"data/processed/CSLR/Final_Split\val\pt")
    parser.add_argument('--val_token_dir',    type=str, default=r"data/processed/CSLR/Final_Split\val\npz")
    parser.add_argument('--pretrain_encoder', type=str, default=r"checkpoints/pretrained/LRS2_V_WER26.1/model.pth")
    parser.add_argument('--resume',           type=str, default=None,
                        help="Resume from a full checkpoint (skips pretrained loading).")
    parser.add_argument('--checkpoint_dir',   type=str, default="outputs/logs/fyp2/obj_b/result",
                        help="Folder for Objective B result JSON and .pth checkpoints.")
    parser.add_argument('--best_model_path',  type=str, default=None,
                        help="Optional explicit best-model .pth path. Defaults to checkpoint_dir/objB_best_cer.pth.")
    parser.add_argument('--experiment_log',   type=str,
                        default="outputs/logs/fyp2/obj_b/result/objB_results.json")

    # Training
    parser.add_argument('--epochs',                  type=int,   default=100)
    parser.add_argument('--batch_size',              type=int,   default=4)
    parser.add_argument('--lr',                      type=float, default=3e-5)
    parser.add_argument('--grad_clip',               type=float, default=5.0)
    parser.add_argument('--seed',                    type=int,   default=42)
    parser.add_argument('--num_workers',             type=int,   default=0)
    parser.add_argument('--amp',                     action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help="Validation-loss patience for early stopping (default: 5).")
    parser.add_argument('--report_constrained_cer', action='store_true',
                        help="Also run repetition-controlled greedy decoding during validation. "
                             "This roughly doubles autoregressive validation time.")
    parser.add_argument('--report_beam_cer', action='store_true',
                        help="Also run joint CTC-attention beam search during validation. "
                             "This is substantially slower than greedy decoding.")
    parser.add_argument('--beam_size', type=int, default=10,
                        help="Number of active beam hypotheses (default: 10).")
    parser.add_argument('--beam_ctc_weight', type=float, default=0.3,
                        help="CTC-prefix score weight; decoder weight is 1 minus this value.")
    parser.add_argument('--beam_length_bonus', type=float, default=0.0,
                        help="Per-token length bonus used during beam search (default: 0).")
    parser.add_argument('--beam_maxlenratio', type=float, default=0.0,
                        help="Maximum output/input length ratio. Zero uses ESPnet end detection.")
    parser.add_argument('--beam_minlenratio', type=float, default=0.0,
                        help="Minimum output/input length ratio (default: 0).")
    parser.add_argument('--best_beam_model_path', type=str, default=None,
                        help="Optional best beam-CER checkpoint path. Defaults to "
                             "checkpoint_dir/objB_best_beam_cer.pth.")
    parser.add_argument('--device', type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


# â”€â”€ Vocabulary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

CHAR_LIST = [
    "<blank>", "<unk>", "'", "0","1","2","3","4","5","6","7","8","9",
    "<space>",
    "A","B","C","D","E","F","G","H","I","J","K","L","M",
    "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "<eos>"
]
VOCAB_SIZE = len(CHAR_LIST)
EOS_ID     = VOCAB_SIZE - 1
BLANK_ID   = CHAR_LIST.index("<blank>")
PAD_ID     = CHAR_LIST.index("<blank>")
CTC_IGNORE_ID = -1


def make_ctc_targets(tokens: torch.Tensor) -> torch.Tensor:
    """Create clean targets for the CTC branch only.

    Decoder targets keep <eos> and use <blank> as padding. ESPnet CTC
    ignores only -1 and does not need <eos>, so we remove both here.
    """
    ctc_targets = tokens.clone()
    ctc_targets[ctc_targets == EOS_ID] = CTC_IGNORE_ID
    ctc_targets[ctc_targets == PAD_ID] = CTC_IGNORE_ID
    return ctc_targets


# â”€â”€ Language Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def detect_language(real_label: str) -> str:
    """Classify sample as 'english', 'mandarin', or 'mixed' from original label."""
    if not real_label:
        return "unknown"
    has_chinese = any('\u4e00' <= c <= '\u9fff' for c in real_label)
    has_latin   = any(c.isalpha() and ord(c) < 128 for c in real_label)
    if has_chinese and has_latin:
        return "mixed"
    elif has_chinese:
        return "mandarin"
    else:
        return "english"


# â”€â”€ Scheduled Sampling â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_sampling_prob(epoch_number: int, ss_start: int, ss_end: int, ss_max_prob: float) -> float:
    """Return the linear sampling probability for a one-based epoch number."""
    ss_max_prob = max(0.0, min(1.0, ss_max_prob))
    if epoch_number < ss_start:
        return 0.0
    if epoch_number >= ss_end:
        return ss_max_prob
    progress = (epoch_number - ss_start) / (ss_end - ss_start)
    return progress * ss_max_prob


def build_scheduled_input(model: E2E, enc_out: torch.Tensor,
                          enc_mask: torch.Tensor, tokens: torch.Tensor,
                          sampling_prob: float, device: str) -> torch.Tensor:
    """Build decoder input mixing ground-truth tokens with model predictions.

    At each step, the next decoder input token is sampled from:
      - the model's argmax prediction  with probability `sampling_prob`
      - the ground-truth token          with probability 1 - `sampling_prob`

    Token selection uses torch.no_grad() so it does not affect the gradient
    graph of the subsequent full forward pass.
    """
    batch_size, max_len = tokens.shape
    sos = torch.full((batch_size, 1), model.sos, dtype=tokens.dtype, device=device)
    ys_in = sos.clone()

    for step in range(max_len - 1):
        with torch.no_grad():
            dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
        preds = dec_out[:, -1, :].argmax(dim=-1)   # (batch,)

        if sampling_prob > 0:
            use_pred = torch.rand(batch_size, device=device) < sampling_prob
        else:
            use_pred = torch.zeros(batch_size, dtype=torch.bool, device=device)

        next_tokens = torch.where(use_pred, preds, tokens[:, step])
        ys_in = torch.cat([ys_in, next_tokens.unsqueeze(1)], dim=1)

    return ys_in


# â”€â”€ Dataset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class VSRDataset(Dataset):
    """Load lip video tensors and labels.

    If a packed ``labels.pt`` file exists in the split folder, labels are loaded
    once during initialisation. Otherwise, the dataset falls back to loading one
    ``.npz`` label file per sample.
    """

    def __init__(self, pt_dir: str, npz_dir: str):
        self.pt_dir = pt_dir
        self.npz_dir = npz_dir
        self.pt_map = {os.path.splitext(f)[0]: os.path.join(pt_dir, f)
                       for f in os.listdir(pt_dir) if f.endswith(".pt")}
        self.npz_map = {os.path.splitext(f)[0]: os.path.join(npz_dir, f)
                        for f in os.listdir(npz_dir) if f.endswith(".npz")}

        split_dir = os.path.dirname(npz_dir.rstrip("\/"))
        self.label_index_path = os.path.join(split_dir, "labels.pt")
        self.label_index = None
        self.samples = None

        if os.path.exists(self.label_index_path):
            self.label_index = torch.load(self.label_index_path, map_location="cpu")
            self.samples = self.label_index.get("samples", {})
            self.keys = sorted(set(self.pt_map) & set(self.samples))
            print(f"  [labels] Loaded packed labels: {self.label_index_path} ({len(self.keys)} samples)")
        else:
            self.keys = sorted(set(self.pt_map) & set(self.npz_map))
            print(f"  [labels] Packed labels not found, using per-sample .npz: {npz_dir}")

        assert len(self.keys) > 0, f"No matching labels/videos found in {pt_dir} / {npz_dir}"

    def __len__(self):
        return len(self.keys)

    def _load_label(self, key: str):
        if self.samples is not None:
            sample = self.samples[key]
            tokens = torch.tensor(sample["token_ids"]).long()
            real_label = str(sample.get("real_label", ""))
        else:
            data = np.load(self.npz_map[key], allow_pickle=True)
            tokens = torch.tensor(data["token_ids"]).long()
            real_label = str(data["real_label"]) if "real_label" in data else ""

        if tokens.numel() == 0 or tokens[-1] != EOS_ID:
            tokens = torch.cat([tokens, torch.tensor([EOS_ID])])
        return tokens, real_label

    def __getitem__(self, idx):
        key = self.keys[idx]
        tokens, real_label = self._load_label(key)
        video = torch.load(self.pt_map[key]).float()

        if video.ndim == 3:
            video = video.unsqueeze(0)
        if video.shape[0] != 1 and video.shape[1] == 1:
            video = video.permute(1, 0, 2, 3)
        if video.shape[0] != 1:
            video = video.mean(dim=0, keepdim=True)

        return video, tokens, real_label


def collate_fn(batch):
    videos, tokens, real_labels = zip(*batch)
    max_T = max(v.shape[1] for v in videos)
    max_L = max(t.shape[0] for t in tokens)
    padded_videos = torch.zeros(len(videos), 1, max_T,
                                videos[0].shape[2], videos[0].shape[3])
    video_lengths = torch.tensor([video.shape[1] for video in videos], dtype=torch.long)
    padded_tokens = torch.full((len(tokens), max_L), PAD_ID, dtype=torch.long)
    for i, (v, t) in enumerate(zip(videos, tokens)):
        padded_videos[i, :, :v.shape[1]] = v
        padded_tokens[i, :t.shape[0]]    = t
    return padded_videos, video_lengths, padded_tokens, list(real_labels)


# â”€â”€ Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_model(args, macaron_style: bool = True, use_cnn_module: bool = True) -> E2E:
    model_args = Namespace(
        adim=256, aheads=4, elayers=12, eunits=2048,
        dlayers=6, dunits=2048,
        dropout_rate=0.1,
        transformer_attn_dropout_rate=0.1,
        transformer_input_layer='conv3d',
        transformer_encoder_attn_layer_type='rel_mha',
        macaron_style=macaron_style,
        use_cnn_module=use_cnn_module,
        cnn_module_kernel=31,
        a_upsample_ratio=1, relu_type='swish', normalization='layernorm',
        mtlalpha=0.3, lsm_weight=0.0,
        transformer_length_normalized_loss=False,
        ctc_type="warpctc", report_cer=False, report_wer=False,
        char_list=CHAR_LIST, sym_blank="<blank>", sym_space="<space>",
    )
    model = E2E(VOCAB_SIZE, model_args).to(args.device)
    model.criterion = LabelSmoothingLoss(
        size=VOCAB_SIZE, padding_idx=PAD_ID, smoothing=0.05, normalize_length=True,
    )
    return model


def load_pretrained(model: E2E, path: str, device: str):
    print(f"Loading pretrained weights from: {path}")
    sd      = torch.load(path, map_location=device)
    md      = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in md and md[k].shape == v.shape}
    md.update(matched)
    model.load_state_dict(md, strict=False)
    print(f"  Matched {len(matched)}/{len(sd)} layers")


# â”€â”€ Token Utilities â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def tokens_to_text(tokens) -> str:
    text = []
    for t in tokens:
        if t in (PAD_ID, EOS_ID):
            continue
        if t < 0 or t >= len(CHAR_LIST):
            text.append("?")
            continue
        ch = CHAR_LIST[t]
        if ch == "<space>":
            text.append(" ")
        elif ch not in ("<blank>", "<unk>"):
            text.append(ch)
    return "".join(text)


def compute_error_stats(pred_tokens, ref_tokens) -> dict:
    from Levenshtein import editops
    pred_text = tokens_to_text(pred_tokens)
    ref_text = tokens_to_text(ref_tokens)
    ops = editops(ref_text, pred_text)
    substitutions = sum(1 for op, _, _ in ops if op == 'replace')
    deletions = sum(1 for op, _, _ in ops if op == 'delete')
    insertions = sum(1 for op, _, _ in ops if op == 'insert')
    if len(ref_text) == 0:
        cer = 0.0 if len(pred_text) == 0 else 1.0
    else:
        cer = (substitutions + deletions + insertions) / len(ref_text)
    return {
        "cer": cer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_chars": len(ref_text),
        "pred_chars": len(pred_text),
    }


def compute_cer(pred_tokens, ref_tokens) -> float:
    return compute_error_stats(pred_tokens, ref_tokens)["cer"]


def make_error_bucket() -> dict:
    return {
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "ref_chars": 0,
        "pred_chars": 0,
        "cer_sum": 0.0,
        "samples": 0,
        "eos_reached": 0,
    }


def add_error_stats(bucket: dict, stats: dict, eos_found: bool) -> None:
    for key in ("substitutions", "deletions", "insertions", "ref_chars", "pred_chars"):
        bucket[key] += stats[key]
    bucket["cer_sum"] += stats["cer"]
    bucket["samples"] += 1
    bucket["eos_reached"] += int(eos_found)


def summarize_error_bucket(bucket: dict) -> dict:
    errors = bucket["substitutions"] + bucket["deletions"] + bucket["insertions"]
    ref_chars = bucket["ref_chars"]
    samples = bucket["samples"]
    return {
        **bucket,
        "cer": errors / ref_chars if ref_chars > 0 else float('nan'),
        "macro_cer": bucket["cer_sum"] / samples if samples > 0 else float('nan'),
        "avg_ref_chars": ref_chars / samples if samples > 0 else float('nan'),
        "avg_pred_chars": bucket["pred_chars"] / samples if samples > 0 else float('nan'),
        "eos_reached_rate": bucket["eos_reached"] / samples if samples > 0 else float('nan'),
    }

def greedy_decode(model: E2E, enc_out: torch.Tensor,
                  enc_mask: torch.Tensor, max_len: int = None):
    device   = enc_out.device
    enc_len  = enc_out.size(1)
    if max_len is None:
        max_len = max(10, min(enc_len * 2, 50))
    ys        = torch.tensor([[model.sos]], device=device)
    found_eos = False
    for _ in range(max_len):
        dec_out, _ = model.decoder(ys, None, enc_out, enc_mask)
        next_tok = dec_out[:, -1, :].argmax(dim=-1)
        ys       = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        if next_tok.item() == EOS_ID:
            found_eos = True
            break
    return ys[0, 1:].cpu().tolist(), found_eos


# â”€â”€ Training â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_beam_search(model: E2E, args) -> BeamSearch:
    scorers = model.scorers()
    scorers["length_bonus"] = LengthBonus(VOCAB_SIZE)
    weights = {
        "decoder": 1.0 - args.beam_ctc_weight,
        "ctc": args.beam_ctc_weight,
        "length_bonus": args.beam_length_bonus,
    }
    return BeamSearch(
        scorers=scorers,
        weights=weights,
        beam_size=args.beam_size,
        vocab_size=VOCAB_SIZE,
        sos=model.sos,
        eos=model.eos,
        token_list=CHAR_LIST,
        pre_beam_score_key="decoder",
    ).to(args.device).eval()


def beam_decode(beam_search: BeamSearch, enc_out: torch.Tensor,
                maxlenratio: float = 0.0, minlenratio: float = 0.0):
    encoded = enc_out.squeeze(0)
    hypotheses = beam_search(
        encoded,
        maxlenratio=maxlenratio,
        minlenratio=minlenratio,
    )
    if not hypotheses:
        return [], False

    tokens = hypotheses[0].yseq[1:].cpu().tolist()
    if maxlenratio == 0.0:
        max_len = encoded.size(0)
    elif maxlenratio < 0.0:
        max_len = -int(maxlenratio)
    else:
        max_len = max(1, int(maxlenratio * encoded.size(0)))

    forced_eos = len(tokens) == max_len + 1 and tokens[-1] == EOS_ID
    eos_found = bool(tokens and tokens[-1] == EOS_ID and not forced_eos)
    return tokens, eos_found

def constrained_greedy_decode(model: E2E, enc_out: torch.Tensor,
                              enc_mask: torch.Tensor, max_len: int = None):
    device = enc_out.device
    enc_len = enc_out.size(1)
    if max_len is None:
        max_len = max(10, min(enc_len * 2, 50))
    ys = torch.tensor([[model.sos]], device=device)
    ngram_size = 3
    found_eos = False
    for _ in range(max_len):
        dec_out, _ = model.decoder(ys, None, enc_out, enc_mask)
        logprobs = torch.log_softmax(dec_out[:, -1, :], dim=-1)
        if ys.size(1) > 1:
            logprobs[0, ys[0, -1].item()] -= 1.5
        if ys.size(1) > ngram_size:
            history = ys[0].tolist()
            seen = {
                tuple(history[index:index + ngram_size])
                for index in range(1, len(history) - ngram_size + 1)
            }
            prefix = tuple(history[-(ngram_size - 1):])
            for candidate in range(logprobs.size(1)):
                if prefix + (candidate,) in seen:
                    logprobs[0, candidate] -= 100.0
        next_token = logprobs.argmax(dim=-1)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        if next_token.item() == EOS_ID:
            found_eos = True
            break
    return ys[0, 1:].cpu().tolist(), found_eos

def train_one_epoch(model: E2E, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    args, scaler=None, epoch: int = 0) -> tuple:
    """Train for one epoch.

    When args.mode == 'teacher_forcing':
        Decoder input is always [SOS, gt_token_0, ..., gt_token_{T-2}].

    When args.mode == 'scheduled_sampling':
        At each decoder step, the input token is either the ground-truth token
        (with prob 1-p) or the model's previous prediction (with prob p), where
        p follows the fixed or linear schedule selected by --ss_schedule.
        This curriculum bridges the training-inference mismatch (exposure bias).
    """
    model.train()
    total_loss = total_tokens = total_correct = 0

    # Current sampling probability (0 = pure TF, capped by ss_max_prob)
    sampling_prob = 0.0
    if args.mode == 'scheduled_sampling':
        if args.ss_schedule == 'fixed':
            sampling_prob = max(0.0, min(1.0, args.ss_max_prob))
        else:
            sampling_prob = get_sampling_prob(
                epoch + 1, args.ss_start_epoch, args.ss_end_epoch, args.ss_max_prob
            )
        print(f"  [SS] Epoch {epoch+1}  sampling_prob={sampling_prob:.3f}  "
              f"(schedule={args.ss_schedule}, start={args.ss_start_epoch}, "
              f"end={args.ss_end_epoch}, max={args.ss_max_prob:.4f})")

    use_amp = scaler is not None

    for videos, video_lengths, tokens, _ in tqdm(loader, desc=f"  train ep{epoch+1}"):
        videos = videos.to(args.device)
        video_lengths = video_lengths.to(args.device)
        tokens = tokens.to(args.device)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            video_mask = (
                torch.arange(videos.size(2), device=args.device).unsqueeze(0)
                < video_lengths.unsqueeze(1)
            ).unsqueeze(1)
            enc_out, enc_mask = model.encoder(videos, video_mask)
            input_lengths = video_lengths
            ctc_targets = make_ctc_targets(tokens)
            ctc_loss = model.ctc(enc_out, input_lengths, ctc_targets)

            if args.mode == 'scheduled_sampling' and sampling_prob > 0:
                ys_in = build_scheduled_input(
                    model, enc_out, enc_mask, tokens, sampling_prob, args.device
                )
            else:
                # Pure teacher forcing
                sos   = torch.full((tokens.size(0), 1), model.sos,
                                   dtype=tokens.dtype, device=args.device)
                ys_in = torch.cat([sos, tokens[:, :-1]], dim=1)

            ys_out     = tokens
            dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
            att_loss   = model.criterion(dec_out, ys_out)
            loss       = 0.3 * ctc_loss + 0.7 * att_loss

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        mask    = ys_out != PAD_ID
        preds   = dec_out.argmax(dim=2)
        correct = (preds == ys_out) & mask

        total_loss    += loss.item() * mask.sum().item()
        total_correct += correct.sum().item()
        total_tokens  += mask.sum().item()

    return total_loss / total_tokens, total_correct / total_tokens, sampling_prob


# â”€â”€ Validation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def validate(model: E2E, loader: DataLoader, args) -> dict:
    """Evaluate with standard greedy decoding and detailed error diagnostics."""
    model.eval()
    total_loss = total_tokens = total_correct = 0
    error_buckets = {
        language: make_error_bucket()
        for language in ("english", "mandarin", "mixed", "unknown")
    }
    overall_errors = make_error_bucket()
    constrained_errors = make_error_bucket() if args.report_constrained_cer else None
    beam_errors = make_error_bucket() if args.report_beam_cer else None
    beam_language_errors = {
        language: make_error_bucket()
        for language in ("english", "mandarin", "mixed", "unknown")
    } if args.report_beam_cer else None
    beam_search = build_beam_search(model, args) if args.report_beam_cer else None

    with torch.no_grad():
        for videos, video_lengths, tokens, real_labels in tqdm(loader, desc="  val"):
            videos = videos.to(args.device)
            video_lengths = video_lengths.to(args.device)
            tokens = tokens.to(args.device)

            video_mask = (
                torch.arange(videos.size(2), device=args.device).unsqueeze(0)
                < video_lengths.unsqueeze(1)
            ).unsqueeze(1)
            enc_out, enc_mask = model.encoder(videos, video_mask)
            if enc_mask is None:
                enc_mask = torch.ones(
                    enc_out.size(0), 1, enc_out.size(1),
                    device=args.device, dtype=torch.bool
                )

            input_lengths = video_lengths
            ctc_targets = make_ctc_targets(tokens)
            ctc_loss = model.ctc(enc_out, input_lengths, ctc_targets)

            sos = torch.full(
                (tokens.size(0), 1), model.sos,
                dtype=tokens.dtype, device=tokens.device
            )
            ys_in = torch.cat([sos, tokens[:, :-1]], dim=1)
            ys_out = tokens

            dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
            att_loss = model.criterion(dec_out, ys_out)

            loss = 0.3 * ctc_loss + 0.7 * att_loss
            mask = ys_out != PAD_ID
            preds = dec_out.argmax(dim=2)
            correct = (preds == ys_out) & mask

            total_loss += loss.item() * mask.sum().item()
            total_correct += correct.sum().item()
            total_tokens += mask.sum().item()

            for index in range(videos.size(0)):
                sample_length = int(video_lengths[index].item())
                enc_out_i = enc_out[index:index + 1, :sample_length]
                enc_mask_i = enc_mask[index:index + 1, :, :sample_length]
                pred_tokens, eos_found = greedy_decode(model, enc_out_i, enc_mask_i)
                ref_tokens = tokens[index].cpu().tolist()
                pred_clean = [
                    token for token in pred_tokens
                    if token not in (PAD_ID, model.sos)
                ]
                ref_clean = [
                    token for token in ref_tokens
                    if token not in (PAD_ID, model.sos)
                ]
                language = detect_language(real_labels[index])
                stats = compute_error_stats(pred_clean, ref_clean)
                add_error_stats(error_buckets[language], stats, eos_found)
                add_error_stats(overall_errors, stats, eos_found)

                if constrained_errors is not None:
                    constrained_tokens, constrained_eos = constrained_greedy_decode(
                        model, enc_out_i, enc_mask_i
                    )
                    constrained_clean = [
                        token for token in constrained_tokens
                        if token not in (PAD_ID, model.sos)
                    ]
                    constrained_stats = compute_error_stats(constrained_clean, ref_clean)
                    add_error_stats(constrained_errors, constrained_stats, constrained_eos)

                if beam_errors is not None:
                    beam_tokens, beam_eos = beam_decode(
                        beam_search,
                        enc_out_i,
                        maxlenratio=args.beam_maxlenratio,
                        minlenratio=args.beam_minlenratio,
                    )
                    beam_clean = [
                        token for token in beam_tokens
                        if token not in (PAD_ID, model.sos)
                    ]
                    beam_stats = compute_error_stats(beam_clean, ref_clean)
                    add_error_stats(beam_errors, beam_stats, beam_eos)
                    add_error_stats(beam_language_errors[language], beam_stats, beam_eos)

    overall = summarize_error_bucket(overall_errors)
    language_summaries = {
        language: summarize_error_bucket(bucket)
        for language, bucket in error_buckets.items()
    }
    results = {
        "val_loss": total_loss / total_tokens,
        "val_acc": total_correct / total_tokens,
        "val_cer": overall["cer"],
        "val_cer_macro": overall["macro_cer"],
        "cer_english": language_summaries["english"]["cer"],
        "cer_mandarin": language_summaries["mandarin"]["cer"],
        "cer_mixed": language_summaries["mixed"]["cer"],
        "n_english": language_summaries["english"]["samples"],
        "n_mandarin": language_summaries["mandarin"]["samples"],
        "n_mixed": language_summaries["mixed"]["samples"],
        "n_total": overall["samples"],
        "eos_reached_rate": overall["eos_reached_rate"],
        "eos_not_reached": overall["samples"] - overall["eos_reached"],
        "avg_ref_chars": overall["avg_ref_chars"],
        "avg_pred_chars": overall["avg_pred_chars"],
        "substitutions": overall["substitutions"],
        "deletions": overall["deletions"],
        "insertions": overall["insertions"],
        "reference_characters": overall["ref_chars"],
    }
    if constrained_errors is not None:
        constrained = summarize_error_bucket(constrained_errors)
        results.update({
            "constrained_val_cer": constrained["cer"],
            "constrained_val_cer_macro": constrained["macro_cer"],
            "constrained_eos_reached_rate": constrained["eos_reached_rate"],
            "constrained_avg_pred_chars": constrained["avg_pred_chars"],
            "constrained_substitutions": constrained["substitutions"],
            "constrained_deletions": constrained["deletions"],
            "constrained_insertions": constrained["insertions"],
        })
    if beam_errors is not None:
        beam = summarize_error_bucket(beam_errors)
        beam_languages = {
            language: summarize_error_bucket(bucket)
            for language, bucket in beam_language_errors.items()
        }
        results.update({
            "beam_val_cer": beam["cer"],
            "beam_val_cer_macro": beam["macro_cer"],
            "beam_eos_reached_rate": beam["eos_reached_rate"],
            "beam_avg_pred_chars": beam["avg_pred_chars"],
            "beam_substitutions": beam["substitutions"],
            "beam_deletions": beam["deletions"],
            "beam_insertions": beam["insertions"],
            "beam_cer_english": beam_languages["english"]["cer"],
            "beam_cer_mandarin": beam_languages["mandarin"]["cer"],
            "beam_cer_mixed": beam_languages["mixed"]["cer"],
            "beam_size": args.beam_size,
            "beam_ctc_weight": args.beam_ctc_weight,
            "beam_decoder_weight": 1.0 - args.beam_ctc_weight,
            "beam_length_bonus": args.beam_length_bonus,
        })
    return results

def main():
    args = get_args()

    if args.beam_size < 1:
        raise ValueError("--beam_size must be at least 1")
    if not 0.0 <= args.beam_ctc_weight < 1.0:
        raise ValueError("--beam_ctc_weight must be at least 0 and below 1")
    if args.beam_minlenratio < 0.0:
        raise ValueError("--beam_minlenratio cannot be negative")
    if args.mode == 'scheduled_sampling' and args.ss_schedule == 'linear':
        if args.ss_end_epoch <= args.ss_start_epoch:
            raise ValueError("--ss_end_epoch must be greater than --ss_start_epoch for a linear schedule")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print(f"Objective B  â€”  mode: {args.mode.upper()}")
    if args.mode == 'scheduled_sampling':
        if args.ss_schedule == 'fixed':
            print(f"  Sampling schedule: fixed at p={args.ss_max_prob:.4f}")
        else:
            print(f"  Sampling schedule: epoch {args.ss_start_epoch} (p=0) "
                  f"to epoch {args.ss_end_epoch} (p={args.ss_max_prob:.4f})")
    print(f"Device  : {args.device}")
    print(f"Pretrain: {args.pretrain_encoder}")
    print("=" * 60)

    # â”€â”€ Data â”€â”€
    train_set = VSRDataset(args.train_video_dir, args.train_token_dir)
    val_set   = VSRDataset(args.val_video_dir,   args.val_token_dir)
    print(f"Train: {len(train_set)} | Val: {len(val_set)}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers
    )

    # â”€â”€ Model â”€â”€
    model = build_model(args)
    if args.resume:
        print(f"Resuming from: {args.resume}")
        sd = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(sd, strict=False)
    else:
        load_pretrained(model, args.pretrain_encoder, args.device)

    # â”€â”€ Differential LR optimizer â”€â”€
    encoder_param_ids = {id(p) for p in model.encoder.parameters()}
    param_groups = [
        {'params': [p for p in model.parameters() if id(p) in encoder_param_ids],
         'lr': args.lr * 0.1},
        {'params': [p for p in model.parameters() if id(p) not in encoder_param_ids],
         'lr': args.lr},
    ]
    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )
    scaler    = torch.cuda.amp.GradScaler() if args.amp else None

    run_checkpoint_dir = args.checkpoint_dir
    os.makedirs(run_checkpoint_dir, exist_ok=True)
    if args.best_model_path is None:
        args.best_model_path = os.path.join(run_checkpoint_dir, "objB_best_cer.pth")
    if args.best_beam_model_path is None:
        args.best_beam_model_path = os.path.join(run_checkpoint_dir, "objB_best_beam_cer.pth")

    os.makedirs(os.path.dirname(args.experiment_log), exist_ok=True)
    os.makedirs(os.path.dirname(args.best_model_path) or ".", exist_ok=True)
    if args.report_beam_cer:
        os.makedirs(os.path.dirname(args.best_beam_model_path) or ".", exist_ok=True)
    print(f"Checkpoints: {run_checkpoint_dir}")
    print(f"Best model : {args.best_model_path}")
    if args.report_beam_cer:
        print(f"Best beam  : {args.best_beam_model_path}")
    print(f"Result log : {args.experiment_log}")

    best_cer      = float('inf')
    best_beam_cer = float('inf')
    best_val_loss = float('inf')
    no_improve    = 0
    results_log   = []

    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}  "
              f"lr_enc={optimizer.param_groups[0]['lr']:.2e}  "
              f"lr_dec={optimizer.param_groups[1]['lr']:.2e}")

        tr_loss, tr_acc, sp = train_one_epoch(
            model, train_loader, optimizer, args, scaler, epoch=epoch
        )
        val_m = validate(model, val_loader, args)

        # â”€â”€ Print summary â”€â”€
        print(f"\nTrain  Loss {tr_loss:.4f} | Acc {tr_acc:.4f}")
        print(f"Val    Loss {val_m['val_loss']:.4f} | Acc {val_m['val_acc']:.4f} "
              f"| CER {val_m['val_cer']:.4f}")
        print("Standard greedy diagnostics:")
        print(f"  EOS reached: {val_m['eos_reached_rate']:.1%} "
              f"({val_m['n_total'] - val_m['eos_not_reached']}/{val_m['n_total']})")
        print(f"  Average characters: reference={val_m['avg_ref_chars']:.2f}, "
              f"prediction={val_m['avg_pred_chars']:.2f}")
        print(f"  Errors: S={val_m['substitutions']} D={val_m['deletions']} "
              f"I={val_m['insertions']} over N={val_m['reference_characters']}")
        if 'constrained_val_cer' in val_m:
            print(f"Constrained greedy: CER={val_m['constrained_val_cer']:.4f} | "
                  f"EOS reached={val_m['constrained_eos_reached_rate']:.1%} | "
                  f"average prediction length={val_m['constrained_avg_pred_chars']:.2f}")
            print(f"  Errors: S={val_m['constrained_substitutions']} "
                  f"D={val_m['constrained_deletions']} I={val_m['constrained_insertions']}")
        if 'beam_val_cer' in val_m:
            print(f"Joint CTC-attention beam: CER={val_m['beam_val_cer']:.4f} | "
                  f"EOS reached naturally={val_m['beam_eos_reached_rate']:.1%} | "
                  f"average prediction length={val_m['beam_avg_pred_chars']:.2f}")
            print(f"  Errors: S={val_m['beam_substitutions']} "
                  f"D={val_m['beam_deletions']} I={val_m['beam_insertions']}")
            print("  Per-language beam CER: "
                  f"English={val_m['beam_cer_english']:.4f}, "
                  f"Mandarin={val_m['beam_cer_mandarin']:.4f}, "
                  f"Mixed={val_m['beam_cer_mixed']:.4f}")
        print("Per-language CER:")
        for lang in ("english", "mandarin", "mixed"):
            n   = val_m[f'n_{lang}']
            cer = val_m[f'cer_{lang}']
            tag = f"{cer:.4f}" if n > 0 else "N/A"
            print(f"  {lang.capitalize():>10}: {tag}  (n={n})")

        results_log.append({
            "epoch":         epoch + 1,
            "mode":          args.mode,
            "sampling_schedule": args.ss_schedule if args.mode == 'scheduled_sampling' else None,
            "sampling_prob": sp,
            "train_loss":    tr_loss,
            "train_acc":     tr_acc,
            **val_m,
        })

        val_cer = val_m['val_cer']
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), args.best_model_path)
            print(f"[best CER] {best_cer:.4f} saved to {args.best_model_path}")

        if 'beam_val_cer' in val_m and val_m['beam_val_cer'] < best_beam_cer:
            best_beam_cer = val_m['beam_val_cer']
            torch.save(model.state_dict(), args.best_beam_model_path)
            print(f"[best beam CER] {best_beam_cer:.4f} saved to {args.best_beam_model_path}")

        val_loss = val_m['val_loss']
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            print(f"[val loss improved] {best_val_loss:.4f}")
        else:
            no_improve += 1
            print(f"[no improvement] Validation loss has not improved for "
                  f"{no_improve}/{args.early_stopping_patience} epoch(s) "
                  f"(best={best_val_loss:.4f})")
        if no_improve >= args.early_stopping_patience:
            print(f"[early stopping] Epoch {epoch + 1}: validation loss plateaued for "
                  f"{args.early_stopping_patience} epochs. Best loss={best_val_loss:.4f}")
            break

        scheduler.step()

        prefix = "vsr_b_ss" if args.mode == 'scheduled_sampling' else "vsr_b_tf"
        epoch_path = os.path.join(run_checkpoint_dir, f"{prefix}_epoch{epoch+1}.pth")
        torch.save(model.state_dict(), epoch_path)

    with open(args.experiment_log, 'w') as f:
        json.dump(results_log, f, indent=2)
    print(f"\nFull results saved to {args.experiment_log}")


if __name__ == "__main__":
    main()
