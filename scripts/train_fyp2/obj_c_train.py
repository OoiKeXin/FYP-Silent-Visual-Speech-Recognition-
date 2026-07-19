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
Objective C: Fine-Tuning Strategy Optimisation
==============================================
This objective compares encoder fine-tuning strategies under the same data,
architecture, seed, validation protocol, and FYP2 early-stopping rule. The goal
is to identify which strategy best preserves pretrained visual speech features
while adapting to the bilingual Pinyin vocabulary.

Run types controlled by --freeze and --lr_schedule:
  1. full_freeze + fixed
     Encoder is frozen; decoder and CTC/head parameters train with fixed LR.

  2. full_freeze + cosine or plateau
     Encoder is frozen; decoder and CTC/head parameters use a scheduler.

  3. partial_freeze + fixed
     Encoder remains trainable at lr * --encoder_lr_scale; decoder/head uses
     the base LR.

  4. partial_freeze + cosine or plateau
     Differential LR is combined with a scheduler.

Training protocol:
  - LRS2 pretrained encoder loaded when --resume is not used
  - Pure teacher forcing
  - Joint CTC + Attention loss with 30/70 weighting
  - AMP and gradient clipping
  - Validation reports overall CER and English / Mandarin / Mixed CER
  - Early stopping monitors validation loss
  - Default patience is --early_stopping_patience 5
  - Default max training budget is --epochs 100

Usage:
    python scripts/train_fyp2/obj_c_train.py --freeze full_freeze --lr_schedule fixed
    python scripts/train_fyp2/obj_c_train.py --freeze full_freeze --lr_schedule cosine
    python scripts/train_fyp2/obj_c_train.py --freeze partial_freeze --lr_schedule fixed
    python scripts/train_fyp2/obj_c_train.py --freeze partial_freeze --lr_schedule cosine
"""

import os
import json
import random

import numpy as np
import torch
from argparse import ArgumentParser, Namespace
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# â”€â”€ Argument Parsing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_args():
    parser = ArgumentParser(description="Objective C: Fine-tuning strategy comparison")

    parser.add_argument('--freeze', type=str, default='partial_freeze',
                        choices=['full_freeze', 'partial_freeze'],
                        help=(
                            "full_freeze    : encoder weights frozen (requires_grad=False)\n"
                            "partial_freeze : encoder trained at lr Ã— encoder_lr_scale  (default)"
                        ))

    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['fixed', 'cosine', 'plateau'],
                        help=(
                            "fixed   : constant learning rate, no scheduler\n"
                            "cosine  : CosineAnnealingLR spanning --epochs (default)\n"
                            "plateau : ReduceLROnPlateau"
                        ))

    # Paths
    parser.add_argument('--train_video_dir',  type=str, default=r"data/processed/CSLR/Final_Split\train\pt")
    parser.add_argument('--train_token_dir',  type=str, default=r"data/processed/CSLR/Final_Split\train\npz")
    parser.add_argument('--val_video_dir',    type=str, default=r"data/processed/CSLR/Final_Split\val\pt")
    parser.add_argument('--val_token_dir',    type=str, default=r"data/processed/CSLR/Final_Split\val\npz")
    parser.add_argument('--pretrain_encoder', type=str, default=r"checkpoints/pretrained/LRS2_V_WER26.1/model.pth")
    parser.add_argument('--resume',           type=str, default=None)
    parser.add_argument('--best_model_path', type=str, default=None,
                        help="Defaults to the selected Objective C run folder.")
    parser.add_argument('--experiment_log',   type=str,
                        default=None,
                        help="Path to output JSON log. Defaults to "
                             "outputs/logs/fyp2/objC_{freeze}_{lr_schedule}.json")

    # Training
    parser.add_argument('--epochs',                  type=int,   default=100)
    parser.add_argument('--batch_size',              type=int,   default=4)
    parser.add_argument('--lr',                      type=float, default=3e-5,
                        help="Base learning rate. Encoder may be scaled depending on strategy.")
    parser.add_argument('--encoder_lr_scale',        type=float, default=0.1,
                        help="Encoder LR multiplier for differential_lr strategy.")
    parser.add_argument('--grad_clip',               type=float, default=5.0)
    parser.add_argument('--seed',                    type=int,   default=42)
    parser.add_argument('--num_workers',             type=int,   default=0)
    parser.add_argument('--amp',                     action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help="Validation-loss patience for early stopping (default: 5).")

    parser.add_argument('--rlrop_factor',   type=float, default=0.5,
                        help="ReduceLROnPlateau: factor by which LR is reduced (default: 0.5).")
    parser.add_argument('--rlrop_patience', type=int,   default=3,
                        help="ReduceLROnPlateau: epochs with no improvement before reducing LR (default: 3).")
    parser.add_argument('--rlrop_min_lr',   type=float, default=1e-7,
                        help="ReduceLROnPlateau: lower bound on LR (default: 1e-7).")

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
PAD_ID     = CHAR_LIST.index("<blank>")
CTC_IGNORE_ID = -1


def make_ctc_targets(tokens: torch.Tensor) -> torch.Tensor:
    ctc_targets = tokens.clone()
    ctc_targets[ctc_targets == EOS_ID] = CTC_IGNORE_ID
    ctc_targets[ctc_targets == PAD_ID] = CTC_IGNORE_ID
    return ctc_targets


# â”€â”€ Language Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def detect_language(real_label: str) -> str:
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
        padded_tokens[i, :t.shape[0]] = t
    return padded_videos, video_lengths, padded_tokens, list(real_labels)


# â”€â”€ Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_model(args) -> E2E:
    model_args = Namespace(
        adim=256, aheads=4, elayers=12, eunits=2048,
        dlayers=6, dunits=2048,
        dropout_rate=0.1, transformer_attn_dropout_rate=0.1,
        transformer_input_layer='conv3d',
        transformer_encoder_attn_layer_type='rel_mha',
        macaron_style=True, use_cnn_module=True, cnn_module_kernel=31,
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
    sd = torch.load(path, map_location=device)
    md = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in md and md[k].shape == v.shape}
    md.update(matched)
    model.load_state_dict(md, strict=False)
    print(f"  Matched {len(matched)}/{len(sd)} layers")


def build_optimizer(model: E2E, args) -> torch.optim.Optimizer:
    """Build optimizer according to freeze strategy.

    full_freeze    : encoder frozen (no grad), single Adam group for decoder/CTC.
    partial_freeze : two param groups â€” encoder at lr Ã— encoder_lr_scale, rest at lr.
    """
    encoder_params    = list(model.encoder.parameters())
    encoder_param_ids = {id(p) for p in encoder_params}
    non_encoder_params = [p for p in model.parameters()
                          if id(p) not in encoder_param_ids]

    if args.freeze == 'full_freeze':
        for p in encoder_params:
            p.requires_grad_(False)
        print(f"  [full_freeze] {sum(p.numel() for p in encoder_params):,} "
              "encoder params frozen")
        optimizer = torch.optim.Adam(non_encoder_params, lr=args.lr)

    else:  # partial_freeze
        enc_lr = args.lr * args.encoder_lr_scale
        optimizer = torch.optim.Adam([
            {'params': encoder_params,     'lr': enc_lr},
            {'params': non_encoder_params, 'lr': args.lr},
        ])
        print(f"  [partial_freeze] encoder lr={enc_lr:.2e}, decoder lr={args.lr:.2e}")

    return optimizer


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
    substitutions = sum(1 for op, _, _ in ops if op == "replace")
    deletions = sum(1 for op, _, _ in ops if op == "delete")
    insertions = sum(1 for op, _, _ in ops if op == "insert")
    if len(ref_text) == 0:
        cer = 0.0 if len(pred_text) == 0 else 1.0
    else:
        cer = (substitutions + deletions + insertions) / len(ref_text)
    return {"cer": cer, "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, "ref_chars": len(ref_text), "pred_chars": len(pred_text)}


def make_error_bucket() -> dict:
    return {"substitutions": 0, "deletions": 0, "insertions": 0,
            "ref_chars": 0, "pred_chars": 0, "cer_sum": 0.0,
            "samples": 0, "eos_reached": 0}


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
    return {**bucket,
            "cer": errors / ref_chars if ref_chars > 0 else float("nan"),
            "macro_cer": bucket["cer_sum"] / samples if samples > 0 else float("nan"),
            "avg_ref_chars": ref_chars / samples if samples > 0 else float("nan"),
            "avg_pred_chars": bucket["pred_chars"] / samples if samples > 0 else float("nan"),
            "eos_reached_rate": bucket["eos_reached"] / samples if samples > 0 else float("nan")}


# â”€â”€ Greedy Decoding â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def greedy_decode(model: E2E, enc_out: torch.Tensor,
                  enc_mask: torch.Tensor, max_len: int = None):
    device = enc_out.device
    enc_len = enc_out.size(1)
    if max_len is None:
        max_len = max(10, min(enc_len * 2, 50))
    ys = torch.tensor([[model.sos]], device=device)
    found_eos = False
    for _ in range(max_len):
        dec_out, _ = model.decoder(ys, None, enc_out, enc_mask)
        next_token = dec_out[:, -1, :].argmax(dim=-1)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        if next_token.item() == EOS_ID:
            found_eos = True
            break
    return ys[0, 1:].cpu().tolist(), found_eos


# â”€â”€ Training â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_one_epoch(model: E2E, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    args, scaler=None, epoch: int = 0) -> tuple:
    model.train()
    # Keep encoder frozen if requested (guard against accidental grad accumulation)
    if args.freeze == 'full_freeze':
        model.encoder.eval()

    total_loss = total_tokens = total_correct = 0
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

            sos    = torch.full((tokens.size(0), 1), model.sos,
                                dtype=tokens.dtype, device=args.device)
            ys_in  = torch.cat([sos, tokens[:, :-1]], dim=1)
            ys_out = tokens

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

    return total_loss / total_tokens, total_correct / total_tokens


# â”€â”€ Validation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def validate(model: E2E, loader: DataLoader, args, epoch: int = None) -> dict:
    """Evaluate with standard greedy decoding and standard corpus CER."""
    model.eval()
    total_loss = total_tokens = total_correct = 0
    error_buckets = {language: make_error_bucket()
                     for language in ("english", "mandarin", "mixed", "unknown")}
    overall_errors = make_error_bucket()
    preview_rows = []
    max_previews = max(0, getattr(args, "preview_samples", 0))
    with torch.no_grad():
        for videos, video_lengths, tokens, real_labels in tqdm(loader, desc="  val"):
            videos = videos.to(args.device)
            video_lengths = video_lengths.to(args.device)
            tokens = tokens.to(args.device)
            video_mask = (torch.arange(videos.size(2), device=args.device).unsqueeze(0)
                          < video_lengths.unsqueeze(1)).unsqueeze(1)
            enc_out, enc_mask = model.encoder(videos, video_mask)
            input_lengths = video_lengths
            ctc_targets = make_ctc_targets(tokens)
            ctc_loss = model.ctc(enc_out, input_lengths, ctc_targets)
            sos = torch.full((tokens.size(0), 1), model.sos,
                             dtype=tokens.dtype, device=tokens.device)
            ys_in = torch.cat([sos, tokens[:, :-1]], dim=1)
            ys_out = tokens
            dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
            att_loss = model.criterion(dec_out, ys_out)
            loss = 0.3 * ctc_loss + 0.7 * att_loss
            token_mask = ys_out != PAD_ID
            predictions = dec_out.argmax(dim=2)
            correct = (predictions == ys_out) & token_mask
            token_count = token_mask.sum().item()
            total_loss += loss.item() * token_count
            total_correct += correct.sum().item()
            total_tokens += token_count
            for index in range(videos.size(0)):
                sample_length = int(video_lengths[index].item())
                enc_out_i = enc_out[index:index + 1, :sample_length]
                enc_mask_i = enc_mask[index:index + 1, :, :sample_length]
                pred_tokens, eos_found = greedy_decode(model, enc_out_i, enc_mask_i)
                ref_tokens = tokens[index].cpu().tolist()
                pred_clean = [token for token in pred_tokens if token not in (PAD_ID, model.sos)]
                ref_clean = [token for token in ref_tokens if token not in (PAD_ID, model.sos)]
                language = detect_language(real_labels[index])
                stats = compute_error_stats(pred_clean, ref_clean)
                add_error_stats(error_buckets[language], stats, eos_found)
                add_error_stats(overall_errors, stats, eos_found)
                if len(preview_rows) < max_previews:
                    preview_rows.append({"language": language, "cer": stats["cer"],
                                         "reference": tokens_to_text(ref_clean),
                                         "prediction": tokens_to_text(pred_clean), "eos": eos_found})
    overall = summarize_error_bucket(overall_errors)
    language_summaries = {language: summarize_error_bucket(bucket)
                          for language, bucket in error_buckets.items()}
    if preview_rows:
        epoch_label = f" epoch {epoch + 1}" if epoch is not None else ""
        print(f"\n  [prediction preview{epoch_label}]")
        for index, row in enumerate(preview_rows, 1):
            eos_tag = "EOS" if row["eos"] else "NO_EOS"
            print(f"    #{index} [{row['language']}] CER={row['cer']:.3f} {eos_tag}")
            print(f"       REF : {row['reference']}")
            print(f"       PRED: {row['prediction']}")
    return {"val_loss": total_loss / total_tokens, "val_acc": total_correct / total_tokens,
            "val_cer": overall["cer"], "val_cer_macro": overall["macro_cer"],
            "cer_english": language_summaries["english"]["cer"],
            "cer_mandarin": language_summaries["mandarin"]["cer"],
            "cer_mixed": language_summaries["mixed"]["cer"],
            "n_english": language_summaries["english"]["samples"],
            "n_mandarin": language_summaries["mandarin"]["samples"],
            "n_mixed": language_summaries["mixed"]["samples"],
            "n_total": overall["samples"], "eos_reached_rate": overall["eos_reached_rate"],
            "eos_not_reached": overall["samples"] - overall["eos_reached"],
            "avg_ref_chars": overall["avg_ref_chars"], "avg_pred_chars": overall["avg_pred_chars"],
            "substitutions": overall["substitutions"], "deletions": overall["deletions"],
            "insertions": overall["insertions"], "reference_characters": overall["ref_chars"]}


# â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    args = get_args()

    # Auto-derive experiment log path if not explicitly set
    if args.experiment_log is None:
        args.experiment_log = (
            f"outputs/logs/fyp2/obj_c/{args.freeze}_{args.lr_schedule}/objC_results.json"
        )

    if args.best_model_path is None:
        args.best_model_path = (
            f"outputs/logs/fyp2/obj_c/{args.freeze}_{args.lr_schedule}/objC_best_cer.pth"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print(f"Objective C  â€”  freeze: {args.freeze.upper()}  |  lr_schedule: {args.lr_schedule.upper()}")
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

    optimizer = build_optimizer(model, args)
    if args.lr_schedule == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.rlrop_factor,
            patience=args.rlrop_patience, min_lr=args.rlrop_min_lr, verbose=True
        )
        print(f"Scheduler: ReduceLROnPlateau  factor={args.rlrop_factor}  "
              f"patience={args.rlrop_patience}  min_lr={args.rlrop_min_lr}")
    elif args.lr_schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-7
        )
        print(f"Scheduler: CosineAnnealingLR  T_max={args.epochs}  eta_min=1e-7")
    else:  # fixed
        scheduler = None
        print("Scheduler: None (fixed LR)")
    scaler    = torch.cuda.amp.GradScaler() if args.amp else None

    os.makedirs(os.path.dirname(args.experiment_log), exist_ok=True)
    os.makedirs(os.path.dirname(args.best_model_path) or ".", exist_ok=True)

    best_cer      = float('inf')
    best_val_loss = float('inf')
    no_improve    = 0
    results_log   = []
    best_epoch    = None

    for epoch in range(args.epochs):
        # Report current LRs for each param group
        lr_info = "  |  ".join(
            f"group{i} lr={g['lr']:.2e}"
            for i, g in enumerate(optimizer.param_groups)
        )
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}  "
              f"[{args.freeze} | {args.lr_schedule}]  {lr_info}")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, args, scaler, epoch=epoch
        )
        val_m = validate(model, val_loader, args)

        print(f"\nTrain  Loss {tr_loss:.4f} | Acc {tr_acc:.4f}")
        print(f"Val    Loss {val_m['val_loss']:.4f} | Acc {val_m['val_acc']:.4f} "
              f"| CER {val_m['val_cer']:.4f}")
        print("Per-language CER:")
        for lang in ("english", "mandarin", "mixed"):
            n   = val_m[f'n_{lang}']
            cer = val_m[f'cer_{lang}']
            tag = f"{cer:.4f}" if n > 0 else "N/A"
            print(f"  {lang.capitalize():>10}: {tag}  (n={n})")

        results_log.append({
            "epoch":       epoch + 1,
            "freeze":      args.freeze,
            "lr_schedule": args.lr_schedule,
            "train_loss":  tr_loss,
            "train_acc":   tr_acc,
            **val_m,
        })

        val_cer = val_m['val_cer']
        if val_cer < best_cer:
            best_cer = val_cer
            best_epoch = epoch + 1
            torch.save(model.state_dict(), args.best_model_path)
            print(f"[best CER] {best_cer:.4f} saved to {args.best_model_path}")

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

        if args.lr_schedule == 'plateau':
            scheduler.step(val_m['val_loss'])
        elif scheduler is not None:
            scheduler.step()

    # Save experiment log with best checkpoint info
    experiment_summary = {
        "freeze": args.freeze,
        "lr_schedule": args.lr_schedule,
        "best_model_path": args.best_model_path,
        "best_cer": best_cer,
        "best_epoch": best_epoch,
        "results_log": results_log
    }
    with open(args.experiment_log, 'w') as f:
        json.dump(experiment_summary, f, indent=2)
    print(f"\nResults saved to {args.experiment_log}")


if __name__ == "__main__":
    main()




