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
Objective E: CTC-Only Baseline Inspired by CSLR Paper 2
=======================================================
This objective tests whether a simpler CTC-only training and decoding pipeline
can improve or stabilise code-switching VSR compared with the hybrid
CTC+Attention objectives used in A-E.

The model architecture is intentionally kept the same as the existing ESPnet
E2E model, but Objective E uses only the encoder and CTC head:

    video -> encoder -> CTC head -> CTC collapse decoding -> text

This makes Objective E a controlled baseline: if CER improves, the gain comes
from the CTC-only objective/decoding style rather than from a new architecture.
It is inspired by the CSLR benchmark paper, which formulates code-switching lip
reading with CTC-based recognition methods.

Training protocol:
  - LRS2 pretrained encoder loaded when --resume is not used
  - CTC loss only; no Transformer decoder loss and no teacher forcing
  - Validation uses CTC greedy collapse decoding, not autoregressive decoding
  - Validation reports overall CER and English / Mandarin / Mixed CER
  - FYP2 early stopping uses validation CER after --min_epochs 20
  - Default patience is --early_stopping_patience 12
  - Default max training budget is --epochs 100

Usage:
    python scripts/train_fyp2/obj_f_train.py
    python scripts/train_fyp2/obj_f_train.py --epochs 100
    python scripts/train_fyp2/obj_f_train.py --resume checkpoints/fyp/obj_f/fyp2_objF_best.pth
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
    parser = ArgumentParser(description="Objective E: CTC-only bilingual VSR baseline")

    # Paths
    parser.add_argument('--train_video_dir', type=str, default=r"data/raw/CSLR_Strata/Final_Split\train\pt")
    parser.add_argument('--train_token_dir', type=str, default=r"data/raw/CSLR_Strata/Final_Split\train\npz")
    parser.add_argument('--val_video_dir',   type=str, default=r"data/raw/CSLR_Strata/Final_Split\val\pt")
    parser.add_argument('--val_token_dir',   type=str, default=r"data/raw/CSLR_Strata/Final_Split\val\npz")
    parser.add_argument('--pretrain_encoder', type=str, default=r"checkpoints/pretrained/LRS2_V_WER26.1/model.pth",
                        help="Path to LRS2 pretrained model.pth. Change to CMLR path for Objective D.")
    parser.add_argument('--resume', type=str, default=None,
                        help="Resume from a full checkpoint (skips pretrained loading).")
    parser.add_argument('--best_model_path', type=str, default="checkpoints/fyp/obj_e/fyp2_objE_best.pth")
    parser.add_argument('--experiment_log',  type=str, default="outputs/logs/fyp2/objE_results.json")

    # Training
    parser.add_argument('--epochs',    type=int,   default=100)
    parser.add_argument('--batch_size',type=int,   default=4)
    parser.add_argument('--lr',        type=float, default=3e-5)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--seed',      type=int,   default=42)
    parser.add_argument('--num_workers',type=int,  default=0)
    parser.add_argument('--amp',       action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=12,
                        help="CER patience after warmup (FYP2 default: 12).")
    parser.add_argument('--min_epochs', type=int, default=20,
                        help="Warmup epochs before CER early stopping is allowed.")

    # Scheduler
    parser.add_argument('--reduce_lr_on_plateau', action='store_true', default=False,
                        help="Use ReduceLROnPlateau instead of CosineAnnealingLR. "
                             "Recommended when resuming from a checkpoint.")
    parser.add_argument('--rlrop_factor',   type=float, default=0.5,
                        help="LR reduction factor on plateau (default: 0.5).")
    parser.add_argument('--rlrop_patience', type=int,   default=3,
                        help="Epochs without val-loss improvement before reducing LR (default: 3).")
    parser.add_argument('--rlrop_min_lr',   type=float, default=1e-7,
                        help="Minimum LR floor for ReduceLROnPlateau (default: 1e-7).")

    # Device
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


# â”€â”€ Language Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â” €â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â”— â"— ⏩

def detect_language(real_label: str) -> str:
    """Classify a sample as 'english', 'mandarin', or 'mixed' from its raw label.

    The CSLR dataset's real_label field contains the original utterance text
    before Pinyin conversion â€” e.g. "tennisæ¯”èµ›" (Mixed), "ä½ å¥½" (Mandarin),
    "THANK YOU" (English).  Unicode CJK Unified Ideographs span U+4E00â€“U+9FFF.
    """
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
    padded_tokens = torch.full((len(tokens), max_L), PAD_ID, dtype=torch.long)

    for i, (v, t) in enumerate(zip(videos, tokens)):
        padded_videos[i, :, :v.shape[1]] = v
        padded_tokens[i, :t.shape[0]] = t

    return padded_videos, padded_tokens, list(real_labels)


# â”€â”€ Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def  build_model(args) -> E2E:
    """Build the ESPnet E2E model: 3D-Conv + 12-layer Conformer encoder +
    6-layer Transformer decoder.  Architecture matches the LRS2 pretrained
    checkpoint so weights can be loaded layer-by-layer.
    """
    model_args = Namespace(
        adim=256, aheads=4,
        elayers=12, eunits=2048,
        dlayers=6,  dunits=2048,
        dropout_rate=0.1,
        transformer_attn_dropout_rate=0.1,
        transformer_input_layer='conv3d',
        transformer_encoder_attn_layer_type='rel_mha',
        macaron_style=False,
        use_cnn_module=False,
        cnn_module_kernel=31,
        a_upsample_ratio=1,
        relu_type='swish',
        normalization='layernorm',
        mtlalpha=0.3,
        lsm_weight=0.0,
        transformer_length_normalized_loss=False,
        ctc_type="warpctc",
        report_cer=False,
        report_wer=False,
        char_list=CHAR_LIST,
        sym_blank="<blank>",
        sym_space="<space>",
    )
    model = E2E(VOCAB_SIZE, model_args).to(args.device)
    model.criterion = LabelSmoothingLoss(
        size=VOCAB_SIZE,
        padding_idx=PAD_ID,
        smoothing=0.05,
        normalize_length=True,
    )
    return model


def load_pretrained(model: E2E, path: str, device: str):
    """Load weights from a pretrained checkpoint, matching only layers whose
    shapes agree.  Mismatched layers (e.g. output projection if vocab differs)
    are skipped, so loading always succeeds regardless of minor arch differences.
    """
    print(f"Loading pretrained weights from: {path}")
    sd = torch.load(path, map_location=device)
    md = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in md and md[k].shape == v.shape}
    md.update(matched)
    model.load_state_dict(md, strict=False)
    print(f"  Matched {len(matched)}/{len(sd)} layers from pretrained checkpoint")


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


def compute_cer(pred_tokens, ref_tokens) -> float:
    from Levenshtein import editops
    pred_text = tokens_to_text(pred_tokens)
    ref_text  = tokens_to_text(ref_tokens)
    if len(ref_text) == 0:
        return 0.0 if len(pred_text) == 0 else 1.0
    ops = editops(ref_text, pred_text)
    S = sum(1 for op, _, _ in ops if op == 'replace')
    D = sum(1 for op, _, _ in ops if op == 'delete')
    I = sum(1 for op, _, _ in ops if op == 'insert')
    C = len(ref_text) - S - D
    denom = S + D + I + C
    return (S + D + I) / denom if denom > 0 else 0.0


# â”€â”€ Greedy Decoding â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def ctc_collapse(frame_tokens, blank_id=BLANK_ID):
    """Collapse frame-level CTC predictions into a token sequence."""
    collapsed = []
    prev = None
    for token in frame_tokens:
        token = int(token)
        if token != blank_id and token != prev:
            collapsed.append(token)
        prev = token
    return collapsed


def ctc_greedy_decode(model: E2E, enc_out: torch.Tensor):
    """Greedy CTC decoding using the model's existing CTC head."""
    frame_preds = model.ctc.argmax(enc_out)
    return [ctc_collapse(seq.tolist()) for seq in frame_preds.cpu()]


# â”€â”€ Training â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_one_epoch(model: E2E, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    args, scaler=None, epoch: int = 0):
    """One CTC-only training epoch.

    The Transformer decoder is not used here. This keeps Objective E close to
    Paper 2's CTC benchmark style while preserving the existing encoder and CTC
    head architecture.
    """
    model.train()
    total_loss, total_cer, total_samples = 0.0, 0.0, 0

    for videos, tokens, _ in tqdm(loader, desc=f"Epoch {epoch+1} [train-ctc]"):
        videos = videos.to(args.device)
        tokens = tokens.to(args.device)
        optimizer.zero_grad(set_to_none=True)

        use_amp = scaler is not None
        with torch.cuda.amp.autocast(enabled=use_amp):
            enc_out, _ = model.encoder(videos, None)
            input_lengths = torch.full(
                (videos.size(0),), enc_out.size(1),
                dtype=torch.long, device=args.device
            )
            loss = model.ctc(enc_out, input_lengths, tokens)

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

        with torch.no_grad():
            pred_batch = ctc_greedy_decode(model, enc_out.detach())
            for i, pred_tokens in enumerate(pred_batch):
                ref_tokens = tokens[i].cpu().tolist()
                pred_clean = [t for t in pred_tokens if t not in (PAD_ID, model.sos)]
                ref_clean = [t for t in ref_tokens if t not in (PAD_ID, model.sos)]
                total_cer += compute_cer(pred_clean, ref_clean)

        batch_size = videos.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    mean_loss = total_loss / max(1, total_samples)
    mean_cer = total_cer / max(1, total_samples)
    return mean_loss, 1.0 - mean_cer


# â”€â”€ Validation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def validate(model: E2E, loader: DataLoader, args):
    """Evaluate with CTC greedy collapse decoding."""
    model.eval()
    total_loss, total_cer, total_samples = 0.0, 0.0, 0
    cer_buckets = {"english": [], "mandarin": [], "mixed": [], "unknown": []}

    with torch.no_grad():
        for videos, tokens, real_labels in tqdm(loader, desc="[val-ctc]"):
            videos = videos.to(args.device)
            tokens = tokens.to(args.device)

            enc_out, _ = model.encoder(videos, None)
            input_lengths = torch.full(
                (videos.size(0),), enc_out.size(1),
                dtype=torch.long, device=args.device
            )
            ctc_loss = model.ctc(enc_out, input_lengths, tokens)
            pred_batch = ctc_greedy_decode(model, enc_out)

            for i, pred_tokens in enumerate(pred_batch):
                ref_tokens = tokens[i].cpu().tolist()
                pred_clean = [t for t in pred_tokens if t not in (PAD_ID, model.sos)]
                ref_clean = [t for t in ref_tokens if t not in (PAD_ID, model.sos)]
                cer = compute_cer(pred_clean, ref_clean)
                lang = detect_language(real_labels[i])
                cer_buckets[lang].append(cer)
                total_cer += cer

            batch_size = videos.size(0)
            total_loss += ctc_loss.item() * batch_size
            total_samples += batch_size

    def safe_mean(lst):
        return sum(lst) / len(lst) if lst else float('nan')

    n_total = sum(len(v) for v in cer_buckets.values())
    all_cer = [c for v in cer_buckets.values() for c in v]

    metrics = {
        "val_loss":      total_loss / max(1, total_samples),
        "val_acc":       1.0 - (total_cer / max(1, total_samples)),
        "val_cer":       safe_mean(all_cer),
        "cer_english":   safe_mean(cer_buckets["english"]),
        "cer_mandarin":  safe_mean(cer_buckets["mandarin"]),
        "cer_mixed":     safe_mean(cer_buckets["mixed"]),
        "n_english":     len(cer_buckets["english"]),
        "n_mandarin":    len(cer_buckets["mandarin"]),
        "n_mixed":       len(cer_buckets["mixed"]),
        "n_total":       n_total,
    }
    return metrics


# â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    args = get_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # â”€â”€ Data â”€â”€
    train_set = VSRDataset(args.train_video_dir, args.train_token_dir)
    val_set   = VSRDataset(args.val_video_dir,   args.val_token_dir)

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
        print(f"Resuming from full checkpoint: {args.resume}")
        sd = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(sd, strict=False)
    else:
        load_pretrained(model, args.pretrain_encoder, args.device)

    # â”€â”€ Optimizer: differential LR (encoder 10Ã— lower than decoder) â”€â”€
    encoder_param_ids = {id(p) for p in model.encoder.parameters()}
    param_groups = [
        {'params': [p for p in model.parameters() if id(p) in encoder_param_ids],
         'lr': args.lr * 0.1},
        {'params': [p for p in model.parameters() if id(p) not in encoder_param_ids],
         'lr': args.lr},
    ]
    optimizer = torch.optim.Adam(param_groups)
    if args.reduce_lr_on_plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.rlrop_factor,
            patience=args.rlrop_patience, min_lr=args.rlrop_min_lr, verbose=True
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    scaler    = torch.cuda.amp.GradScaler() if args.amp else None

    # â”€â”€ Config summary â”€â”€
    enc_lr = args.lr * 0.1
    sched_str = (
        f"ReduceLROnPlateau  factor={args.rlrop_factor}  patience={args.rlrop_patience}  min_lr={args.rlrop_min_lr}"
        if args.reduce_lr_on_plateau
        else f"CosineAnnealingLR  T_max={args.epochs}  eta_min=1e-7"
    )
    sep = "=" * 55
    print(f"\n{sep}")
    print("  Objective E - CTC-Only Baseline + Differential LR")
    print(sep)
    print(f"  [Training]")
    print(f"    Epochs          : {args.epochs}")
    print(f"    Batch size      : {args.batch_size}")
    print(f"    Base LR         : {args.lr:.2e}")
    print(f"    Encoder LR      : {enc_lr:.2e}  (base Ã— 0.1 â€” differential)")
    print(f"    Grad clip       : {args.grad_clip}")
    print(f"    Seed            : {args.seed}")
    print(f"    AMP             : {args.amp}")
    print(f"    Early stopping  : CER patience={args.early_stopping_patience}, min_epochs={args.min_epochs}")
    print(f"  [Scheduler]")
    print(f"    {sched_str}")
    print(f"  [Architecture]")
    print(f"    Encoder  : Conformer Ã— 12L  (adim=256, heads=4, eunits=2048)")
    print(f"    Decoder  : not used by Objective E training/validation")
    print(f"    Input    : 3D-Conv â†’ RelMHA  |  Norm: LayerNorm  |  Act: Swish")
    print(f"    Vocab    : {VOCAB_SIZE} tokens")
    print(f"  [Loss]")
    print(f"    CTC only        : no attention decoder loss")
    print(f"    Label smoothing : not used in CTC-only training")
    print(f"  [Data]")
    print(f"    Train : {len(train_set)}  |  Val : {len(val_set)}")
    print(f"    Pretrain        : {args.pretrain_encoder}")
    print(f"    Log             : {args.experiment_log}")
    print(f"    Best model path : {args.best_model_path}")
    print(f"{sep}\n")

    # â”€â”€ Training loop â”€â”€
    best_cer        = float('inf')
    no_improve      = 0
    results_log     = []

    os.makedirs(os.path.dirname(args.experiment_log), exist_ok=True)
    os.makedirs(os.path.dirname(args.best_model_path) or ".", exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}  |  LR encoder={optimizer.param_groups[0]['lr']:.2e}  decoder={optimizer.param_groups[1]['lr']:.2e}")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, args, scaler, epoch=epoch
        )
        val_metrics = validate(model, val_loader, args)

        # â”€â”€ Print summary â”€â”€
        print(f"\nTrain  Loss {tr_loss:.4f} | Acc {tr_acc:.4f}")
        print(f"Val    Loss {val_metrics['val_loss']:.4f} | CTC-score {val_metrics['val_acc']:.4f} | CER {val_metrics['val_cer']:.4f}")
        print(f"Per-language CER:")
        for lang in ("english", "mandarin", "mixed"):
            n   = val_metrics[f'n_{lang}']
            cer = val_metrics[f'cer_{lang}']
            tag = f"{cer:.4f}" if n > 0 else "N/A"
            print(f"  {lang.capitalize():>10}: {tag}  (n={n})")

        epoch_record = {
            'epoch':      epoch + 1,
            'train_loss': tr_loss,
            'train_acc':  tr_acc,
            **val_metrics,
        }
        results_log.append(epoch_record)

        # FYP2: CER-based early stopping with warmup and high patience
        val_cer = val_metrics['val_cer']
        if epoch >= args.min_epochs - 1:
            if val_cer < best_cer:
                best_cer = val_cer
                no_improve = 0
                torch.save(model.state_dict(), args.best_model_path)
                print(f"✅ CER improved: {best_cer:.4f} — saved to {args.best_model_path}")
            else:
                no_improve += 1
                print(f"⚠️  CER not improved for {no_improve}/{args.early_stopping_patience} epoch(s) "
                      f"(best={best_cer:.4f})")

            if no_improve >= args.early_stopping_patience:
                print(f"🛑 Early stopping at epoch {epoch+1}: CER plateaued for "
                      f"{args.early_stopping_patience} epochs. Best CER={best_cer:.4f}")
                break
        else:
            print(f"⏳ Warmup phase ({epoch+1}/{args.min_epochs}), CER early stopping disabled")

        if args.reduce_lr_on_plateau:
            scheduler.step(val_metrics['val_loss'])
        else:
            scheduler.step()

        # Epoch checkpoint
        torch.save(model.state_dict(), f"vsr_objF_epoch{epoch+1}.pth")

    # â”€â”€ Save full results log â”€â”€
    with open(args.experiment_log, 'w') as f:
        json.dump(results_log, f, indent=2)
    print(f"\nResults saved to {args.experiment_log}")


if __name__ == "__main__":
    main()




