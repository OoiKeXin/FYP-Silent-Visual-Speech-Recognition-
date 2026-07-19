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
Objective A: Pinyin as a Phonemic Bridge for Bilingual VSR
===========================================================
This objective tests whether Mandarin Pinyin romanisation can share one
Latin-style output vocabulary with English for code-switching visual speech
recognition. Instead of using separate language-specific output heads, the
model keeps a single compact token set for English letters, digits, space,
blank, unknown, and EOS.

Hypothesis: the LRS2-pretrained Conformer encoder has language-agnostic visual
speech features that can adapt to both English and Pinyin-transcribed Mandarin.
If CER quickly plateaus, it suggests Pinyin unification alone is insufficient
and motivates later objectives on training strategy, pretraining source, and
curriculum learning.

Training protocol:
  - LRS2 pretrained encoder loaded when --resume is not used
  - Pure teacher forcing
  - Joint CTC + Attention loss
  - Differential learning rate for encoder vs decoder/head parameters
  - Validation reports overall CER and English / Mandarin / Mixed CER
  - Early stopping monitors validation loss
  - Default patience is --early_stopping_patience 5
  - Default max training budget is --epochs 100

Usage:
    python scripts/train_fyp2/obj_a_train.py
    python scripts/train_fyp2/obj_a_train.py --lr 1e-4 --epochs 100
    python scripts/train_fyp2/obj_a_train.py --resume checkpoints/fyp/obj_a/fyp2_objA_best.pth
"""

import os
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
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
    parser = ArgumentParser(description="Objective A: Bilingual VSR fine-tuning (LRS2 pretrain + Pinyin vocab)")

    # Paths
    parser.add_argument('--train_video_dir', type=str, default=r"data/processed/CSLR/Final_Split\train\pt")
    parser.add_argument('--train_token_dir', type=str, default=r"data/processed/CSLR/Final_Split\train\npz")
    parser.add_argument('--val_video_dir',   type=str, default=r"data/processed/CSLR/Final_Split\val\pt")
    parser.add_argument('--val_token_dir',   type=str, default=r"data/processed/CSLR/Final_Split\val\npz")
    parser.add_argument('--pretrain_encoder', type=str, default=r"checkpoints/pretrained/LRS2_V_WER26.1/model.pth",
                        help="Path to LRS2 pretrained model.pth. Change to CMLR path for Objective D.")
    parser.add_argument('--resume', type=str, default=None,
                        help="Resume from a full checkpoint (skips pretrained loading).")
    parser.add_argument('--best_model_path', type=str, default="outputs/logs/fyp2/obj_a/result/objA_best_cer.pth")
    parser.add_argument('--experiment_log',  type=str, default="outputs/logs/fyp2/obj_a/result/objA_results.json")

    # Training
    parser.add_argument('--epochs',    type=int,   default=100)
    parser.add_argument('--batch_size',type=int,   default=4)
    parser.add_argument('--lr',        type=float, default=3e-5)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--seed',      type=int,   default=42)
    parser.add_argument('--num_workers',type=int,  default=0)
    parser.add_argument('--amp',       action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help="Validation-loss patience for early stopping (default: 5).")
    parser.add_argument('--preview_samples', type=int, default=3,
                        help="Number of validation reference/prediction examples to print each preview epoch.")
    parser.add_argument('--preview_every', type=int, default=1,
                        help="Print validation previews every N epochs. Use 0 to disable.")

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


# Language Detection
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


# Dataset 
class VSRDataset(Dataset):
    """Load lip video tensors and labels.

    If a packed ``labels.pt`` file exists in the split folder, labels are loaded
    once during initialisation. Otherwise, the dataset falls back to loading one
    ``.npz`` label file per sample.
    """

    # Look for video tensors and labels files
    def __init__(self, pt_dir: str, npz_dir: str):
        self.pt_dir = pt_dir
        self.npz_dir = npz_dir

        # 2 Lookup dictionaries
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
        # Make sure that each sample has both a video and label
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


# Model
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
        macaron_style=True,
        use_cnn_module=True,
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


# Token Utilities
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


# Greedy Decoding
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
                    args, scaler=None, epoch: int = 0):
    """One training epoch with pure teacher-forcing and joint CTC+attention loss.

    Loss = 0.3 * CTC_loss + 0.7 * Attention_loss

    The encoder receives 10Ã— lower LR than the decoder (differential LR),
    preserving pretrained visual representations while allowing the decoder
    to adapt to the bilingual Pinyin vocabulary.
    """
    model.train()
    total_loss, total_tokens, total_correct = 0, 0, 0

    for videos, video_lengths, tokens, _ in tqdm(loader, desc=f"Epoch {epoch+1} [train]"):
        videos = videos.to(args.device)
        video_lengths = video_lengths.to(args.device)
        tokens = tokens.to(args.device)
        optimizer.zero_grad(set_to_none=True)

        use_amp = scaler is not None
        ctx = torch.cuda.amp.autocast() if use_amp else torch.no_grad().__class__()

        # â”€â”€ Forward pass â”€â”€
        with torch.cuda.amp.autocast(enabled=use_amp):
            video_mask = (
                torch.arange(videos.size(2), device=args.device).unsqueeze(0)
                < video_lengths.unsqueeze(1)
            ).unsqueeze(1)
            enc_out, enc_mask = model.encoder(videos, video_mask)
            input_lengths = video_lengths

            # CTC loss (frame-level)
            ctc_targets = make_ctc_targets(tokens)
            ctc_loss = model.ctc(enc_out, input_lengths, ctc_targets)

            # Teacher forcing: decoder input = [SOS] + tokens[:-1]
            sos      = torch.full((tokens.size(0), 1), model.sos,
                                  dtype=tokens.dtype, device=args.device)
            ys_in    = torch.cat([sos, tokens[:, :-1]], dim=1)
            ys_out   = tokens

            dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
            att_loss   = model.criterion(dec_out, ys_out)

            loss = 0.3 * ctc_loss + 0.7 * att_loss

        # â”€â”€ Backward â”€â”€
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

        # â”€â”€ Metrics â”€â”€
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


# Main 
def main():
    args = get_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load datasets and create DataLoaders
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

    # Model
    model = build_model(args)
    if args.resume:
        print(f"Resuming from full checkpoint: {args.resume}")
        sd = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(sd, strict=False)
    else:
        load_pretrained(model, args.pretrain_encoder, args.device)

    # Optimizer: differential LR (encoder 10Ã— lower than decoder)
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
    print("  Objective A Teacher-Forcing + Differential LR")
    print(sep)
    print(f"  [Training]")
    print(f"    Epochs          : {args.epochs}")
    print(f"    Batch size      : {args.batch_size}")
    print(f"    Base LR         : {args.lr:.2e}")
    print(f"    Encoder LR      : {enc_lr:.2e}  (base Ã— 0.1 â€” differential)")
    print(f"    Grad clip       : {args.grad_clip}")
    print(f"    Seed            : {args.seed}")
    print(f"    AMP             : {args.amp}")
    print(f"    Early stopping  : val-loss patience={args.early_stopping_patience}")
    print(f"  [Scheduler]")
    print(f"    {sched_str}")
    print(f"  [Architecture]")
    print(f"    Encoder  : Relative-attention Transformer ? 12L (adim=256, heads=4, eunits=2048)")
    print(f"    Decoder  : Transformer Ã— 6L (adim=256, dunits=2048)")
    print(f"    Input    : 3D-Conv â†’ RelMHA  |  Norm: LayerNorm  |  Act: Swish")
    print(f"    Vocab    : {VOCAB_SIZE} tokens")
    print(f"  [Loss]")
    print(f"    Joint CTC/Attn  mtlalpha=0.3  (â†’ 30% CTC + 70% Attn)")
    print(f"    Label smoothing : 0.05")
    print(f"  [Data]")
    print(f"    Train : {len(train_set)}  |  Val : {len(val_set)}")
    print(f"    Pretrain        : {args.pretrain_encoder}")
    print(f"    Log             : {args.experiment_log}")
    print(f"    Best model path : {args.best_model_path}")
    print(f"{sep}\n")

    # Training loop                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         
    best_cer        = float('inf')
    best_val_loss   = float('inf')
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
        preview_enabled = args.preview_every > 0 and ((epoch + 1) % args.preview_every == 0)
        original_preview_samples = args.preview_samples
        if not preview_enabled:
            args.preview_samples = 0
        val_metrics = validate(model, val_loader, args, epoch=epoch)
        args.preview_samples = original_preview_samples

        # â”€â”€ Print summary â”€â”€
        print(f"\nTrain  Loss {tr_loss:.4f} | Acc {tr_acc:.4f}")
        print(f"Val    Loss {val_metrics['val_loss']:.4f} | Acc {val_metrics['val_acc']:.4f} | CER {val_metrics['val_cer']:.4f}")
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

        val_cer = val_metrics['val_cer']
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), args.best_model_path)
            print(f"[best CER] {best_cer:.4f} saved to {args.best_model_path}")

        val_loss = val_metrics['val_loss']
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

        if args.reduce_lr_on_plateau:
            scheduler.step(val_metrics['val_loss'])
        else:
            scheduler.step()

        # Epoch checkpoint
        epoch_path = os.path.join(
            os.path.dirname(args.best_model_path), f"objA_epoch{epoch+1}.pth"
        )
        torch.save(model.state_dict(), epoch_path)

    # â”€â”€ Save full results log â”€â”€
    with open(args.experiment_log, 'w') as f:
        json.dump(results_log, f, indent=2)
    print(f"\nResults saved to {args.experiment_log}")


if __name__ == "__main__":
    main()





