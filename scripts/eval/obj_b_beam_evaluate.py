#!/usr/bin/env python3
"""Tune Objective B joint CTC-attention beam search and evaluate the test split.

The validation split selects one decoding configuration. That configuration is
then frozen and evaluated once on the test split. Encoder outputs are cached so
the visual encoder is run only once per sample during the grid search.
"""

from argparse import ArgumentParser, Namespace
from itertools import product
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
for search_path in (REPO_ROOT / "src", REPO_ROOT / "vendor", REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from scripts.train_fyp2 import obj_b_train as obj_b


def parse_number_list(value, converter, name):
    try:
        values = [converter(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: {value}") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty")
    return values


def get_args():
    parser = ArgumentParser(
        description="Tune Objective B beam search on validation, then evaluate test once."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the trained objB_best_cer.pth checkpoint.")
    parser.add_argument("--stage", required=True, choices=["tune", "test"],
                        help="Tune on validation or evaluate test using saved tuning results.")
    parser.add_argument("--val_video_dir", default=r"data/processed/CSLR/Final_Split\val\pt")
    parser.add_argument("--val_token_dir", default=r"data/processed/CSLR/Final_Split\val\npz")
    parser.add_argument("--test_video_dir", default=r"data/processed/CSLR/Final_Split\test\pt")
    parser.add_argument("--test_token_dir", default=r"data/processed/CSLR/Final_Split\test\npz")
    parser.add_argument("--output_dir", default="outputs/logs/fyp2/obj_b/beam_evaluation")
    parser.add_argument("--tuning_results", default=None,
                        help="Tuning JSON for --stage test. Defaults to output_dir/beam_validation_tuning.json.")
    parser.add_argument("--beam_sizes", default="3,5")
    parser.add_argument("--ctc_weights", default="0.1,0.3")
    parser.add_argument("--length_bonuses", default="0.2")
    parser.add_argument("--minlenratios", default="0.1")
    parser.add_argument("--maxlenratio", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional sample limit for a quick smoke test only.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def validate_args(args):
    required_paths = [args.checkpoint]
    if args.stage == "tune":
        required_paths.extend((args.val_video_dir, args.val_token_dir))
    else:
        required_paths.extend((args.test_video_dir, args.test_token_dir, args.tuning_results))
    for required_path in required_paths:
        if not os.path.exists(required_path):
            raise FileNotFoundError(required_path)
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("--max_samples must be at least 1")
    if args.maxlenratio < 0.0:
        raise ValueError("--maxlenratio cannot be negative")


def read_checkpoint_state(checkpoint_path, device):
    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a model state dictionary")
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


def infer_encoder_options(state):
    keys = tuple(state)
    macaron_style = any(".feed_forward_macaron." in key for key in keys)
    use_cnn_module = any(".conv_module." in key for key in keys)
    return macaron_style, use_cnn_module


def load_checkpoint(model, state):
    model.load_state_dict(state, strict=True)

def make_loader(video_dir, token_dir, args):
    dataset = obj_b.VSRDataset(video_dir, token_dir)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=obj_b.collate_fn,
        num_workers=args.num_workers,
    )


def cache_encoder_outputs(model, loader, args, split_name):
    cached = []
    model.eval()
    with torch.no_grad():
        for videos, video_lengths, tokens, real_labels in tqdm(loader, desc=f"encode {split_name}"):
            videos = videos.to(args.device)
            video_lengths = video_lengths.to(args.device)
            video_mask = (
                torch.arange(videos.size(2), device=args.device).unsqueeze(0)
                < video_lengths.unsqueeze(1)
            ).unsqueeze(1)
            enc_out, enc_mask = model.encoder(videos, video_mask)
            for index in range(videos.size(0)):
                encoded_length = enc_out.size(1)
                if enc_mask is not None:
                    mask_length = int(enc_mask[index].reshape(-1).sum().item())
                    if mask_length > 0:
                        encoded_length = min(encoded_length, mask_length)
                reference = [
                    token for token in tokens[index].tolist()
                    if token not in (obj_b.PAD_ID, model.sos)
                ]
                cached.append({
                    "encoded": enc_out[index, :encoded_length].detach().cpu(),
                    "reference": reference,
                    "language": obj_b.detect_language(real_labels[index]),
                })
                if args.max_samples is not None and len(cached) >= args.max_samples:
                    return cached
    return cached


def summarize_samples(overall_bucket, language_buckets):
    overall = obj_b.summarize_error_bucket(overall_bucket)
    per_language = {}
    for language, bucket in language_buckets.items():
        if bucket["samples"] > 0:
            per_language[language] = obj_b.summarize_error_bucket(bucket)
    return {
        "cer": overall["cer"],
        "macro_cer": overall["macro_cer"],
        "samples": overall["samples"],
        "substitutions": overall["substitutions"],
        "deletions": overall["deletions"],
        "insertions": overall["insertions"],
        "reference_characters": overall["ref_chars"],
        "average_reference_length": overall["avg_ref_chars"],
        "average_prediction_length": overall["avg_pred_chars"],
        "eos_reached_rate": overall["eos_reached_rate"],
        "per_language": {
            language: {
                "cer": summary["cer"],
                "macro_cer": summary["macro_cer"],
                "samples": summary["samples"],
                "substitutions": summary["substitutions"],
                "deletions": summary["deletions"],
                "insertions": summary["insertions"],
            }
            for language, summary in per_language.items()
        },
    }


def evaluate_config(model, cached_samples, config, args, split_name):
    beam_args = Namespace(
        beam_size=config["beam_size"],
        beam_ctc_weight=config["ctc_weight"],
        beam_length_bonus=config["length_bonus"],
        device=args.device,
    )
    beam_search = obj_b.build_beam_search(model, beam_args)
    overall_bucket = obj_b.make_error_bucket()
    language_buckets = {
        language: obj_b.make_error_bucket()
        for language in ("english", "mandarin", "mixed", "unknown")
    }
    for sample in tqdm(cached_samples, desc=f"beam {split_name}", leave=False):
        encoded = sample["encoded"].unsqueeze(0).to(args.device)
        predicted, eos_found = obj_b.beam_decode(
            beam_search,
            encoded,
            maxlenratio=args.maxlenratio,
            minlenratio=config["minlenratio"],
        )
        predicted = [
            token for token in predicted
            if token not in (obj_b.PAD_ID, model.sos)
        ]
        stats = obj_b.compute_error_stats(predicted, sample["reference"])
        obj_b.add_error_stats(overall_bucket, stats, eos_found)
        obj_b.add_error_stats(language_buckets[sample["language"]], stats, eos_found)
    result = {"config": config, **summarize_samples(overall_bucket, language_buckets)}
    del beam_search
    return result


def build_grid(args):
    beam_sizes = parse_number_list(args.beam_sizes, int, "beam sizes")
    ctc_weights = parse_number_list(args.ctc_weights, float, "CTC weights")
    length_bonuses = parse_number_list(args.length_bonuses, float, "length bonuses")
    minlenratios = parse_number_list(args.minlenratios, float, "minimum length ratios")
    if any(value < 1 for value in beam_sizes):
        raise ValueError("Every beam size must be at least 1")
    if any(not 0.0 <= value < 1.0 for value in ctc_weights):
        raise ValueError("Every CTC weight must be at least 0 and below 1")
    if any(value < 0.0 for value in minlenratios):
        raise ValueError("Minimum length ratios cannot be negative")
    return [
        {
            "beam_size": beam_size,
            "ctc_weight": ctc_weight,
            "decoder_weight": 1.0 - ctc_weight,
            "length_bonus": length_bonus,
            "minlenratio": minlenratio,
            "maxlenratio": args.maxlenratio,
        }
        for beam_size, ctc_weight, length_bonus, minlenratio in product(
            beam_sizes, ctc_weights, length_bonuses, minlenratios
        )
    ]


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def tune_validation(model, args):
    validation_loader = make_loader(args.val_video_dir, args.val_token_dir, args)
    validation_cache = cache_encoder_outputs(model, validation_loader, args, "validation")
    grid = build_grid(args)
    print(f"Tuning {len(grid)} beam configurations on {len(validation_cache)} validation samples")

    validation_results = []
    for index, config in enumerate(grid, start=1):
        print(f"[{index}/{len(grid)}] {config}")
        result = evaluate_config(model, validation_cache, config, args, "validation")
        validation_results.append(result)
        print(
            f"  CER={result['cer']:.4f} | EOS={result['eos_reached_rate']:.1%} | "
            f"avg_ref={result['average_reference_length']:.2f} | "
            f"avg_pred={result['average_prediction_length']:.2f}"
        )

    validation_results.sort(
        key=lambda result: (
            result["cer"],
            abs(result["average_prediction_length"] - result["average_reference_length"]),
            result["config"]["beam_size"],
        )
    )
    best_validation = validation_results[0]
    write_json(
        args.tuning_results,
        {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "selection_metric": "validation corpus CER",
            "best": best_validation,
            "all_results": validation_results,
        },
    )
    print(f"Best validation configuration: {best_validation['config']}")
    print(f"Best validation CER: {best_validation['cer']:.4f}")
    print(f"Tuning results saved to: {args.tuning_results}")


def evaluate_test(model, args):
    with open(args.tuning_results, "r", encoding="utf-8") as file:
        tuning_results = json.load(file)
    tuned_checkpoint = Path(tuning_results["checkpoint"]).resolve()
    current_checkpoint = Path(args.checkpoint).resolve()
    if tuned_checkpoint != current_checkpoint:
        raise ValueError(
            "The tuning results were produced from a different checkpoint: "
            f"{tuned_checkpoint}"
        )
    best_validation = tuning_results["best"]
    test_loader = make_loader(args.test_video_dir, args.test_token_dir, args)
    test_cache = cache_encoder_outputs(model, test_loader, args, "test")
    test_result = evaluate_config(
        model, test_cache, best_validation["config"], args, "test"
    )
    write_json(os.path.join(args.output_dir, "beam_test_results.json"), test_result)
    write_json(
        os.path.join(args.output_dir, "beam_evaluation_summary.json"),
        {
            "checkpoint": str(current_checkpoint),
            "validation_selection": best_validation,
            "test_evaluation": test_result,
            "test_was_used_for_tuning": False,
        },
    )
    print(f"Selected beam configuration: {best_validation['config']}")
    print(f"Final test CER: {test_result['cer']:.4f}")
    print(f"Results saved in: {args.output_dir}")


def main():
    args = get_args()
    if args.tuning_results is None:
        args.tuning_results = os.path.join(args.output_dir, "beam_validation_tuning.json")
    validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    state = read_checkpoint_state(args.checkpoint, args.device)
    macaron_style, use_cnn_module = infer_encoder_options(state)
    print(
        "Checkpoint encoder architecture: "
        f"macaron_style={macaron_style}, use_cnn_module={use_cnn_module}"
    )
    model = obj_b.build_model(
        args,
        macaron_style=macaron_style,
        use_cnn_module=use_cnn_module,
    )
    load_checkpoint(model, state)
    model.eval()

    if args.stage == "tune":
        tune_validation(model, args)
    else:
        evaluate_test(model, args)


if __name__ == "__main__":
    main()