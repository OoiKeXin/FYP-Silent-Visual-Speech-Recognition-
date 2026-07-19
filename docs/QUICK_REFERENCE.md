# CSLR Preprocessing - Quick Reference

## ðŸ“¦ Files Created

| File | Purpose | Key Classes/Functions |
|------|---------|----------------------|
| `scripts/data/cslr_preprocessing.py` | Main module | `CSLRDataset`, `normalize_video_shape()`, `collate_fn()`, `create_dataloaders()` |
| `scripts/data/cslr_utils.py` | Utilities | `inspect_sample()`, `batch_statistics()`, `validate_dataset()`, `generate_data_report()` |
| `docs/preprocessing/PREPROCESSING_GUIDE.md` | Full documentation | Architecture, usage, troubleshooting |
| `docs/preprocessing/PREPROCESSING_SUMMARY.md` | Project overview | Summary of implementation |
| `docs/QUICK_REFERENCE.md` | This file | Cheat sheet for developers |

---

## ðŸŽ¯ Common Tasks

### Load Dataset
```python
from cslr_preprocessing import CSLRDataset
dataset = CSLRDataset("path/to/pt", "path/to/npz")
video, tokens, label = dataset[idx]
print(video.shape)   # (1, T, H, W)
print(tokens.shape)  # (L,)
```

### Create DataLoader
```python
from torch.utils.data import DataLoader
from cslr_preprocessing import CSLRDataset, collate_fn

loader = DataLoader(
    CSLRDataset("pt", "npz"),
    batch_size=32,
    collate_fn=collate_fn,
    num_workers=4,
    pin_memory=True
)

for videos, tokens, labels in loader:
    # videos: (B, 1, T, H, W)
    # tokens: (B, L)
    pass
```

### Create All Loaders (Train/Val/Test)
```python
from cslr_preprocessing import create_dataloaders

loaders = create_dataloaders(
    train_pt_dir="data/train/pt",
    train_npz_dir="data/train/npz",
    val_pt_dir="data/val/pt",
    val_npz_dir="data/val/npz",
    batch_size=32,
    num_workers=4
)

# Use:
# loaders['train']
# loaders['val']
```

### Inspect Sample
```python
from cslr_utils import inspect_sample, print_inspection

result = inspect_sample("000_005_019", "pt_dir", "npz_dir")
print_inspection(result)
```

### Get Dataset Statistics
```bash
python scripts/data/cslr_utils.py --stats
python scripts/data/cslr_utils.py --stats --max_samples 100
```

### Validate Dataset
```bash
python scripts/data/cslr_utils.py --validate
```

### Generate Report
```bash
python scripts/data/cslr_utils.py --report outputs/report.json
```

---

## ðŸ“ Data Formats

### Input: NPZ File
```python
import numpy as np
data = np.load("sample.npz", allow_pickle=True)
# Keys available:
# - token_ids: array of ints (e.g., [12, 3, 5, 14, ...])
# - real_label: str (e.g., "HELLO WORLD")
```

### Input: PT File
```python
import torch
video = torch.load("sample.pt")
# Possible shapes:
# - (T, H, W)          â†’ 3D
# - (C, T, H, W)       â†’ 4D
# - (T, C, H, W)       â†’ 4D (requires transpose)
# After processing â†’ (1, T, H, W)
```

### Output: Batch from DataLoader
```python
videos, tokens, labels = next(iter(loader))

# videos:
#   shape: (B, 1, max_T, H, W)
#   dtype: float32
#   values: [-1, 1] (normalized)
#   padding: 0

# tokens:
#   shape: (B, max_L)
#   dtype: int64
#   values: [0, VOCAB_SIZE)
#   padding: 0 (PAD_ID)

# labels:
#   type: List[str]
#   example: ["HELLO", "ä½ å¥½", "HELLOä½ å¥½"]
```

---

## ðŸ”¤ Vocabulary (41 tokens)

```
0:       <blank>      (padding)
1:       <unk>        (unknown)
2:       '            (apostrophe)
3-12:    0-9          (digits)
13:      <space>      (delimiter)
14-39:   A-Z          (letters)
40:      <eos>        (end-of-sequence)
```

### Character List
```python
CHAR_LIST = [
    "<blank>", "<unk>", "'", "0","1","2","3","4","5","6","7","8","9",
    "<space>",
    "A","B","C","D","E","F","G","H","I","J","K","L","M",
    "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "<eos>"
]
```

### Constants
```python
VOCAB_SIZE = 41
EOS_ID = 40
BLANK_ID = 0
PAD_ID = 0
```

---

## ðŸ” Language Detection

```python
from cslr_preprocessing import detect_language

lang = detect_language("HELLO")           # "english"
lang = detect_language("ä½ å¥½")             # "mandarin"
lang = detect_language("HELLOä½ å¥½")        # "mixed"
lang = detect_language("")                # "unknown"
```

**Detection Rules:**
- **English**: ASCII letters (A-Z, a-z) only
- **Mandarin**: CJK ideographs (U+4E00â€“U+9FFF) only
- **Mixed**: Both present
- **Unknown**: Neither or empty

---

## âš™ï¸ Preprocessing Steps

### Video Normalization
```python
from cslr_preprocessing import normalize_video_shape

# Input: various shapes
video = torch.load("sample.pt")  # (3, 500, 88, 88) or similar

# Normalize
video = normalize_video_shape(video)  # â†’ (1, 500, 88, 88)
```

**Handles:**
- 3D â†’ 4D conversion (add channel)
- Multi-channel â†’ single channel (mean)
- Channel-first â†” temporal-first (transpose)
- Edge cases (empty sequences, single frames)

### Token Processing
```python
# 1. Load
token_ids = data["token_ids"]

# 2. Convert to tensor
tokens = torch.tensor(token_ids).long()

# 3. Ensure EOS
if tokens[-1] != EOS_ID:
    tokens = torch.cat([tokens, torch.tensor([EOS_ID])])

# 4. Validate range
tokens = torch.clamp(tokens, 0, VOCAB_SIZE - 1)
```

### Batch Collation
```python
# Videos:
# - Input: (1, T_i, H, W) for each sample
# - Output: (B, 1, max_T, H, W) with zero-padding

# Tokens:
# - Input: (L_i,) for each sample
# - Output: (B, max_L) with PAD_ID padding
```

---

## ðŸ› ï¸ Troubleshooting

### Shape Mismatch Error
**Problem**: `Expected 4D tensor, got 3D`
```python
# Solution: normalization happens automatically
# But if needed manually:
if video.ndim == 3:
    video = video.unsqueeze(0)
```

### Missing EOS Token
**Problem**: Sequence doesn't end with EOS_ID
```python
# Solution: automatically added
if tokens[-1] != EOS_ID:
    tokens = torch.cat([tokens, torch.tensor([EOS_ID])])
```

### Token Out of Range
**Problem**: Token ID â‰¥ VOCAB_SIZE
```python
# Solution: clipped automatically
tokens = torch.clamp(tokens, 0, VOCAB_SIZE - 1)
```

### NaN Values
**Problem**: `torch.isnan(video).any()` is True
```python
# Check with validation:
python scripts/data/cslr_utils.py --validate

# Fix in preprocessing:
video = torch.where(torch.isnan(video), 0, video)
```

---

## ðŸ“Š Performance Tuning

### Memory Usage (Per Sample)
```
Video:  ~3.2 MB (float32, 1Ã—500Ã—88Ã—88)
Tokens: ~0.5 KB (int64, ~50 tokens)
Total:  ~3.2 MB per sample
```

### Batch Memory
```
Batch size 1:   ~3.2 MB
Batch size 8:   ~25.6 MB
Batch size 32:  ~102.4 MB
Batch size 64:  ~204.8 MB
```

### DataLoader Optimization
```python
# Best practice:
loader = DataLoader(
    dataset,
    batch_size=32,        # Adjust based on GPU memory
    shuffle=True,         # Randomize order
    num_workers=4,        # Parallel I/O (set to 0 on Windows WSL)
    pin_memory=True,      # GPU memory pre-allocation
    prefetch_factor=2,    # Buffer batches
)
```

### Tips
- **num_workers=0** if on Windows or experiencing issues
- **batch_size** limited by GPU VRAM:
  - 8GB GPU: batch_size â‰¤ 2
  - 16GB GPU: batch_size â‰¤ 5
  - 24GB GPU: batch_size â‰¤ 7
- Use **AMP** (Automatic Mixed Precision) for 2Ã— speedup
  ```python
  from torch.cuda.amp import autocast
  with autocast():
      output = model(videos)
  ```

---

## ðŸ”„ Integration with Training

### Minimal Training Loop
```python
from cslr_preprocessing import create_dataloaders
import torch.nn.functional as F

loaders = create_dataloaders("train/pt", "train/npz")
model = YourModel().cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(100):
    for videos, tokens, labels in loaders['train']:
        videos = videos.cuda()
        tokens = tokens.cuda()
        
        output = model(videos)
        loss = F.cross_entropy(output, tokens)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## ðŸ“š API Reference Summary

### CSLRDataset
```python
dataset = CSLRDataset(pt_dir, npz_dir, verbose=True)
video, tokens, real_label = dataset[idx]
len(dataset)
```

### normalize_video_shape
```python
video = normalize_video_shape(video, target_shape="(1, T, H, W)")
# Returns: (1, T, H, W) float32 tensor
```

### detect_language
```python
lang = detect_language(real_label)
# Returns: "english" | "mandarin" | "mixed" | "unknown"
```

### collate_fn
```python
padded_videos, padded_tokens, labels = collate_fn(batch)
# padded_videos: (B, 1, max_T, H, W)
# padded_tokens: (B, max_L)
# labels: List[str]
```

### create_dataloaders
```python
loaders = create_dataloaders(
    train_pt_dir, train_npz_dir,
    val_pt_dir, val_npz_dir,
    batch_size=32, num_workers=4
)
# Returns: {"train": DataLoader, "val": DataLoader}
```

---

## ðŸŽ“ Examples

### Example 1: Simple Batch Processing
```python
from cslr_preprocessing import CSLRDataset, collate_fn
from torch.utils.data import DataLoader

dataset = CSLRDataset("pt", "npz")
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_fn)

for videos, tokens, labels in loader:
    print(f"Batch shapes: {videos.shape}, {tokens.shape}")
    # Process batch...
```

### Example 2: Single Sample Access
```python
dataset = CSLRDataset("pt", "npz")
video, tokens, label = dataset[0]

print(f"Language: {label}")
print(f"Video: {video.shape}")
print(f"Tokens: {tokens}")
```

### Example 3: Dataset Analysis
```python
python scripts/data/cslr_utils.py --stats
python scripts/data/cslr_utils.py --validate
python scripts/data/cslr_utils.py --report output.json
```

---

**Last Updated**: June 16, 2026

