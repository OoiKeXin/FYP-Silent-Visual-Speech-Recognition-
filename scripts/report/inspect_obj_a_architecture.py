#!/usr/bin/env python3
"""Inspect Objective A data flow and model architecture.

This script does not train the model. It imports the FYP2 Objective A training
script, builds the dataset/model, optionally loads the pretrained encoder, and
runs one small forward pass to print shapes and loss components.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader, Subset


REPO_ROOT = Path(__file__).resolve().parents[2]
OBJ_A_PATH = REPO_ROOT / "scripts" / "train_fyp2" / "obj_a_train.py"


def import_obj_a():
    spec = importlib.util.spec_from_file_location("obj_a_train_inspected", OBJ_A_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def count_params(module: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def fmt_params(n: int) -> str:
    return f"{n:,} ({n / 1_000_000:.2f}M)"


def print_section(title: str):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def preview_tokens(obj_a, tokens: torch.Tensor, max_items: int = 40) -> str:
    ids = tokens[:max_items].tolist()
    pieces = []
    for token_id in ids:
        if 0 <= int(token_id) < len(obj_a.CHAR_LIST):
            pieces.append(obj_a.CHAR_LIST[int(token_id)])
        else:
            pieces.append(f"<BAD:{int(token_id)}>")
    return " ".join(pieces)


def language_counts(labels: Iterable[str], obj_a) -> dict[str, int]:
    counts = {"english": 0, "mandarin": 0, "mixed": 0, "unknown": 0}
    for label in labels:
        counts[obj_a.detect_language(label)] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Inspect Objective A architecture and data flow")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_pretrained", action="store_true")
    args = parser.parse_args()

    obj_a = import_obj_a()
    train_args = obj_a.get_args()
    train_args.device = args.device
    train_args.batch_size = args.batch_size
    train_args.num_workers = 0

    print_section("1. Runtime")
    print(f"Repo root       : {REPO_ROOT}")
    print(f"ObjA script     : {OBJ_A_PATH}")
    print(f"Python device   : {train_args.device}")
    print(f"Torch version   : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(f"Torch CUDA      : {torch.version.cuda}")

    print_section("2. Vocabulary")
    print(f"Vocab size      : {obj_a.VOCAB_SIZE}")
    print(f"Blank/PAD ID    : {obj_a.BLANK_ID} / {obj_a.PAD_ID}")
    print(f"EOS ID          : {obj_a.EOS_ID}")
    print(f"CTC ignore ID   : {obj_a.CTC_IGNORE_ID}")
    print(f"Char list       : {obj_a.CHAR_LIST}")

    print_section("3. Dataset")
    train_set = obj_a.VSRDataset(train_args.train_video_dir, train_args.train_token_dir)
    val_set = obj_a.VSRDataset(train_args.val_video_dir, train_args.val_token_dir)
    print(f"Train samples   : {len(train_set)}")
    print(f"Val samples     : {len(val_set)}")
    print(f"Train video dir : {train_args.train_video_dir}")
    print(f"Train token dir : {train_args.train_token_dir}")
    print(f"Val video dir   : {train_args.val_video_dir}")
    print(f"Val token dir   : {train_args.val_token_dir}")

    sample_index = min(max(args.sample_index, 0), len(train_set) - 1)
    video, tokens, real_label = train_set[sample_index]
    ctc_targets = obj_a.make_ctc_targets(tokens.unsqueeze(0))[0]
    print("\nSingle sample preview")
    print(f"Sample index    : {sample_index}")
    print(f"Video shape     : {tuple(video.shape)}  expected (1, T, H, W)")
    print(f"Token shape     : {tuple(tokens.shape)}")
    print(f"Language group  : {obj_a.detect_language(real_label)}")
    print(f"Real label      : {real_label.encode('unicode_escape').decode()}")
    print(f"Decoder tokens  : {preview_tokens(obj_a, tokens)}")
    print(f"CTC targets     : {ctc_targets.tolist()}")
    print(f"CTC ignored     : {(ctc_targets == obj_a.CTC_IGNORE_ID).sum().item()} token(s)")

    print_section("4. Batch Collation")
    loader = DataLoader(
        Subset(train_set, list(range(min(args.batch_size, len(train_set))))),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=obj_a.collate_fn,
        num_workers=0,
    )
    batch_videos, batch_tokens, batch_labels = next(iter(loader))
    batch_ctc_targets = obj_a.make_ctc_targets(batch_tokens)
    print(f"Batch video     : {tuple(batch_videos.shape)}  expected (B, 1, T, H, W)")
    print(f"Batch tokens    : {tuple(batch_tokens.shape)}  decoder target with EOS/PAD")
    print(f"Batch CTC target: {tuple(batch_ctc_targets.shape)}  EOS/PAD converted to -1")
    print(f"Batch languages : {language_counts(batch_labels, obj_a)}")
    print(f"PAD count       : {(batch_tokens == obj_a.PAD_ID).sum().item()}")
    print(f"EOS count       : {(batch_tokens == obj_a.EOS_ID).sum().item()}")
    print(f"CTC ignore count: {(batch_ctc_targets == obj_a.CTC_IGNORE_ID).sum().item()}")

    print_section("5. Model Architecture")
    model = obj_a.build_model(train_args)
    total, trainable = count_params(model)
    enc_total, enc_trainable = count_params(model.encoder)
    dec_total, dec_trainable = count_params(model.decoder)
    ctc_total, ctc_trainable = count_params(model.ctc)
    print(f"Model class     : {model.__class__.__name__}")
    print(f"Encoder class   : {model.encoder.__class__.__name__}")
    print(f"Decoder class   : {model.decoder.__class__.__name__}")
    print(f"CTC class       : {model.ctc.__class__.__name__}")
    print(f"Total params    : {fmt_params(total)} trainable={fmt_params(trainable)}")
    print(f"Encoder params  : {fmt_params(enc_total)} trainable={fmt_params(enc_trainable)}")
    print(f"Decoder params  : {fmt_params(dec_total)} trainable={fmt_params(dec_trainable)}")
    print(f"CTC params      : {fmt_params(ctc_total)} trainable={fmt_params(ctc_trainable)}")
    print(f"mtlalpha        : {model.mtlalpha}  script loss = 0.3*CTC + 0.7*Attention")
    print(f"SOS/EOS/Blank   : {model.sos}/{model.eos}/{model.blank}")

    if not args.skip_pretrained:
        print_section("6. Pretrained Loading")
        obj_a.load_pretrained(model, train_args.pretrain_encoder, train_args.device)
    else:
        print_section("6. Pretrained Loading")
        print("Skipped by --skip_pretrained")

    print_section("7. One-Batch Forward Check")
    model.eval()
    batch_videos = batch_videos.to(train_args.device)
    batch_tokens = batch_tokens.to(train_args.device)
    with torch.no_grad():
        enc_out, enc_mask = model.encoder(batch_videos, None)
        input_lengths = torch.full(
            (batch_videos.size(0),), enc_out.size(1), dtype=torch.long, device=train_args.device
        )
        batch_ctc_targets = obj_a.make_ctc_targets(batch_tokens)
        ctc_loss = model.ctc(enc_out, input_lengths, batch_ctc_targets)
        sos = torch.full((batch_tokens.size(0), 1), model.sos, dtype=batch_tokens.dtype, device=train_args.device)
        ys_in = torch.cat([sos, batch_tokens[:, :-1]], dim=1)
        ys_out = batch_tokens
        dec_out, _ = model.decoder(ys_in, None, enc_out, enc_mask)
        att_loss = model.criterion(dec_out, ys_out)
        joint_loss = 0.3 * ctc_loss + 0.7 * att_loss
        preds = dec_out.argmax(dim=2)
        mask = ys_out != obj_a.PAD_ID
        token_acc = (((preds == ys_out) & mask).sum().float() / mask.sum().float()).item()

    print(f"Encoder output  : {tuple(enc_out.shape)}")
    print(f"Encoder mask    : {None if enc_mask is None else tuple(enc_mask.shape)}")
    print(f"Decoder input   : {tuple(ys_in.shape)}")
    print(f"Decoder output  : {tuple(dec_out.shape)}")
    print(f"CTC loss        : {float(ctc_loss):.4f}")
    print(f"Attention loss  : {float(att_loss):.4f}")
    print(f"Joint loss      : {float(joint_loss):.4f}")
    print(f"TF token acc    : {token_acc:.4f}")
    print("\nInspection complete.")


if __name__ == "__main__":
    main()
