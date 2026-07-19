# CSLR Preprocessing Pipeline Guide

## Overview

This preprocessing pipeline handles the CSLR (Chinese Sign Language Recognition) dataset, specifically the pre-extracted visual features and token sequences used for Visual Speech Recognition (VSR) training.

### Key Components

| File | Purpose |
|------|---------|
| `scripts/data/cslr_preprocessing.py` | Main preprocessing module with dataset class and collation functions |
| `scripts/data/cslr_utils.py` | Utility functions for data inspection, validation, and reporting |

## Dataset Structure

The CSLR dataset is organized as paired files:

```
data/processed/CSLR/Final_Split/
â”œâ”€â”€ train/
â”‚   â”œâ”€â”€ pt/          (video tensors)
â”‚   â””â”€â”€ npz/         (token sequences)
â”œâ”€â”€ val/
â”‚   â”œâ”€â”€ pt/
â”‚   â””â”€â”€ npz/
â””â”€â”€ test/
    â”œâ”€â”€ pt/
    â””â”€â”€ npz/
```

### File Formats

#### NPZ Files (Token Sequences)
- **Format**: NumPy compressed archive
- **Contents**:
  - `token_ids`: int64 array of Pinyin tokens (e.g., `[12, 3, 5, 14, ...]`)
  - `real_label`: str, original utterance (e.g., "HELLO" or "ä½ å¥½" or "HELLOä½ å¥½")
- **Size**: ~1-2 KB per file

#### PT Files (Video Tensors)
- **Format**: PyTorch tensor (torch.save)
- **Shape**: Usually `(C, T, H, W)` where:
  - C = channels (1-3)
  - T = temporal frames (variable)
  - H, W = spatial dimensions (typically 88Ã—88 for lip crops)
- **Dtype**: float32
- **Value range**: [âˆ’1, 1] (normalized)
- **Size**: ~3.2 MB per file (fixed size pre-extraction)

## Vocabulary

The model uses 41 tokens (39 visible + 2 reserved):

```
ID  Token        ID  Token        ID  Token
0   <blank>      14  A             28  N
1   <unk>        15  B             29  O
2   '            ...              30  P
3-12 0-9         27  M             31-39 Q-Z
13  <space>                        40  <eos>
```

Special tokens:
- **`<blank>` (ID=0)**: Padding token for batch collation
- **`<space>` (ID=13)**: Separator between words/pinyin syllables
- **`<eos>` (ID=40)**: End-of-sequence marker (automatically added)

## Language Classification

Automatic detection based on Unicode ranges:

| Detection | Pattern | Example |
|-----------|---------|---------|
| English | ASCII letters only | "HELLO" |
| Mandarin | CJK ideographs (U+4E00â€“U+9FFF) | "ä½ å¥½" |
| Mixed | Both present | "HELLOä½ å¥½" |

## Preprocessing Pipeline

### Input â†’ Output Transformation

```
Raw NPZ             Raw PT              Preprocessing
â”€â”€â”€â”€â”€â”€â”€â”€â”€           â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€          â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
token_ids: [...]    tensor: (C,T,H,W)   âœ“ Normalize video shape to (1,T,H,W)
real_label: "..."   dtype: float32      âœ“ Ensure EOS token at sequence end
                    values: [âˆ’1,1]      âœ“ Clip tokens to [0, VOCAB_SIZE)
                                        âœ“ Batch-wise padding

Output Dataset
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
video:    (B, 1, T, H, W) - padded to max T
tokens:   (B, L) - padded to max L with PAD_ID
labels:   List[str] - original utterances
```

### Video Normalization Logic

The preprocessing handles various input shapes automatically:

```python
Input Shape             Action                  Output Shape
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€          â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€        â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
(T, H, W)              Add channel dim         (1, T, H, W)
(1, T, H, W)           No change               (1, T, H, W)
(3, T, H, W)           Take mean over C        (1, T, H, W)
(T, 1, H, W)           Transpose               (1, T, H, W)
(C, H, W)              Add temporal dim        (1, 1, H, W)
```

## Usage Examples

### Basic Usage: Load Dataset

```python
from cslr_preprocessing import CSLRDataset
import torch
from torch.utils.data import DataLoader

# Initialize dataset
dataset = CSLRDataset(
    pt_dir="data/processed/CSLR/Final_Split/test/pt",
    npz_dir="data/processed/CSLR/Final_Split/test/npz"
)

# Access single sample
video, tokens, real_label = dataset[0]
print(video.shape)    # (1, T, H, W)
print(tokens.shape)   # (L,)
print(real_label)     # "HELLO WORLD"
```

### Batch Loading

```python
from cslr_preprocessing import CSLRDataset, collate_fn
from torch.utils.data import DataLoader

dataset = CSLRDataset("path/to/pt", "path/to/npz")
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=2
)

for batch_videos, batch_tokens, batch_labels in loader:
    print(batch_videos.shape)   # (B, 1, max_T, H, W)
    print(batch_tokens.shape)   # (B, max_L)
    print(len(batch_labels))    # B
    
    # Use in model training
    model_output = model(batch_videos, batch_tokens)
```

### Create Train/Val/Test Loaders

```python
from cslr_preprocessing import create_dataloaders

loaders = create_dataloaders(
    train_pt_dir="data/processed/CSLR/Final_Split/train/pt",
    train_npz_dir="data/processed/CSLR/Final_Split/train/npz",
    val_pt_dir="data/processed/CSLR/Final_Split/val/pt",
    val_npz_dir="data/processed/CSLR/Final_Split/val/npz",
    batch_size=16,
    shuffle_train=True
)

for batch in loaders['train']:
    videos, tokens, labels = batch
    # Train...

for batch in loaders['val']:
    videos, tokens, labels = batch
    # Validate...
```

### Inspect Sample Details

```bash
# List statistics for first 10 samples
python scripts/data/cslr_preprocessing.py --num_samples 10

# Detailed inspection with utilities
python scripts/data/cslr_utils.py --inspect 000_005_019
```

### Generate Dataset Report

```bash
# Full dataset statistics and validation
python scripts/data/cslr_utils.py --stats --validate

# Save comprehensive report
python scripts/data/cslr_utils.py --report outputs/data_report.json
```

## Preprocessing Steps in Detail

### 1. Token Loading & Processing

```python
# Load from NPZ
data = np.load(npz_path, allow_pickle=True)
token_ids = data["token_ids"]  # e.g., array([12, 3, 5])
real_label = data["real_label"]  # e.g., "HELLO"

# Convert to tensor
tokens = torch.tensor(token_ids).long()

# Ensure EOS at end
if tokens[-1] != EOS_ID:
    tokens = torch.cat([tokens, torch.tensor([EOS_ID])])

# Validate range
tokens = torch.clamp(tokens, 0, VOCAB_SIZE - 1)
```

### 2. Video Loading & Normalization

```python
# Load from PT
video = torch.load(pt_path).float()  # e.g., shape (3, 500, 88, 88)

# Normalize to (1, T, H, W)
if video.ndim == 3:
    video = video.unsqueeze(0)

if video.shape[0] > 1:
    # Multiple channels â†’ take mean
    video = video.mean(dim=0, keepdim=True)

# Result: (1, T, H, W)
assert video.shape[0] == 1
```

### 3. Batch Collation

```python
# Collect samples
videos = [v1, v2, v3]  # shapes: (1,T1,H,W), (1,T2,H,W), (1,T3,H,W)
tokens_list = [t1, t2, t3]  # lengths: L1, L2, L3

# Find maximums
max_T = max(v.shape[1] for v in videos)  # e.g., 500
max_L = max(t.shape[0] for t in tokens_list)  # e.g., 50

# Create padded tensors
padded_videos = torch.zeros(3, 1, max_T, H, W)  # Padding: 0
padded_tokens = torch.full((3, max_L), PAD_ID, dtype=torch.long)  # Padding: 0

# Fill with data
padded_videos[0, :, :T1] = v1
padded_tokens[0, :L1] = t1
# ... repeat for other samples
```

## Common Issues & Solutions

### Issue: Shape Mismatch Errors

**Problem**: `RuntimeError: Expected 4D tensor, got 3D`

**Solution**: The preprocessing automatically handles this, but if you encounter it:
```python
# Ensure 4D before passing to model
if video.ndim == 3:
    video = video.unsqueeze(0)
```

### Issue: Token ID Out of Range

**Problem**: Tokens have values â‰¥ VOCAB_SIZE

**Solution**: Already handled in preprocessing with clipping:
```python
tokens = torch.clamp(tokens, 0, VOCAB_SIZE - 1)
```

### Issue: Missing EOS Tokens

**Problem**: Sequence doesn't end with EOS_ID

**Solution**: Automatically appended in preprocessing:
```python
if tokens[-1] != EOS_ID:
    tokens = torch.cat([tokens, torch.tensor([EOS_ID])])
```

### Issue: NaN Values in Video

**Problem**: Video contains NaN or Inf

**Solution**: Check data integrity and normalize values:
```python
if torch.isnan(video).any():
    print(f"Warning: NaN detected in {sample_id}")
    video = torch.where(torch.isnan(video), torch.zeros_like(video), video)
```

## Dataset Statistics (Test Set Example)

```
Total Samples: 100
Video Shapes: 
  (1, 500, 88, 88): 95
  (1, 480, 88, 88): 5

Token Lengths:
  Min: 8, Max: 65, Mean: 35.2

Language Distribution:
  English: 34 (34%)
  Mandarin: 33 (33%)
  Mixed: 33 (33%)
```

## Performance Tips

### 1. Data Loading

```python
# Use multiple workers for faster I/O
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,  # CPU workers
    pin_memory=True  # Speed up GPU transfer
)
```

### 2. Memory Usage

- Batch size determines max memory:
  - Batch size 1: ~50 MB (100Ã—500 frames @ 88Ã—88)
  - Batch size 32: ~1.6 GB
  
- Recommendations:
  - GPU with 8GB: batch_size=8-16
  - GPU with 16GB: batch_size=32-64
  - GPU with 24GB+: batch_size=64+

### 3. Preprocessing Caching

```python
# Pre-load frequently used splits to RAM
dataset = CSLRDataset("path/to/pt", "path/to/npz")
# Large datasets: consider pre-extracting to SSD
```

## Integration with Training

```python
# Typical training loop
from cslr_preprocessing import CSLRDataset, collate_fn

dataset = CSLRDataset("train/pt", "train/npz")
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_fn)

for epoch in range(num_epochs):
    for videos, tokens, labels in loader:
        videos = videos.to(device)
        tokens = tokens.to(device)
        
        # Forward pass
        output = model(videos)
        loss = criterion(output, tokens)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## References

- Dataset: CSLR (Chinese Sign Language Recognition)
- Original preprocessing code: `scripts/train/obj_a_train.py`
- Evaluation code: `scripts/eval/test_objectives.py`
- Model: ESPnet E2E Transformer-based VSR

---

**Last Updated**: 2026-06-16  
**Version**: 1.0

