# CSLR Preprocessing Scripts - Summary

## ðŸ“‹ Created Files

### 1. **cslr_preprocessing.py** - Main Module
Complete preprocessing pipeline for CSLR dataset with:

**Key Classes:**
- `CSLRDataset`: Load paired .npz (tokens) and .pt (videos) files
- Functions: `normalize_video_shape()`, `detect_language()`, `collate_fn()`, `create_dataloaders()`

**Features:**
- Automatic video shape normalization to (1, T, H, W)
- Language detection (English/Mandarin/Mixed)
- Token sequence validation with EOS token insertion
- Batch collation with dynamic padding
- Full documentation and type hints

**Usage:**
```bash
# Example: inspect dataset
python scripts/data/cslr_preprocessing.py --pt_dir data/processed/CSLR/Final_Split/test/pt \
                              --npz_dir data/processed/CSLR/Final_Split/test/npz

# In code:
from cslr_preprocessing import CSLRDataset, create_dataloaders
dataset = CSLRDataset("path/to/pt", "path/to/npz")
loaders = create_dataloaders("train/pt", "train/npz", "val/pt", "val/npz")
```

---

### 2. **cslr_utils.py** - Utility Functions
Advanced data analysis and validation tools:

**Inspection:**
- `inspect_sample()`: Detailed single-sample analysis
- Prints raw/normalized shapes, value ranges, token sequences, language detection

**Statistics:**
- `batch_statistics()`: Dataset-wide statistics
- Video shapes, token length distribution, language breakdown
- Comprehensive summary with min/max/mean/std

**Validation:**
- `validate_dataset()`: Integrity checking
- Detects invalid token IDs, missing EOS, NaN/Inf values, mismatches
- Generates detailed issue reports

**Reporting:**
- `generate_data_report()`: JSON report generation
- Metadata, statistics, validation results all in one file

**CLI Commands:**
```bash
# Inspect specific sample
python scripts/data/cslr_utils.py --inspect 000_005_019

# Dataset statistics
python scripts/data/cslr_utils.py --stats

# Validate entire dataset
python scripts/data/cslr_utils.py --validate

# Generate JSON report
python scripts/data/cslr_utils.py --report outputs/data_report.json
```

---

### 3. **PREPROCESSING_GUIDE.md** - Documentation
Complete reference guide covering:

- Dataset structure and file formats
- Vocabulary specification (41 tokens)
- Language classification logic
- Preprocessing pipeline step-by-step
- Usage examples (basic to advanced)
- Common issues and solutions
- Performance optimization tips
- Integration with training loops

---

## ðŸ” Key Preprocessing Methods Discovered

### From NPZ Files:
- **token_ids**: Integer array of Pinyin romanization tokens
- **real_label**: Original utterance text (for language classification)

### From PT Files:
- **Video tensors**: Pre-extracted lip crops in variable shape
  - Usually (C, T, H, W): channels Ã— temporal Ã— height Ã— width
  - ~500 frames, 88Ã—88 spatial resolution

### Processing Pipeline:

```
LOAD               NORMALIZE              BATCH
â”€â”€â”€â”€â”€              â”€â”€â”€â”€â”€â”€â”€â”€â”€              â”€â”€â”€â”€â”€
â†“ PT (video)       â†“ Shape â†’ (1,T,H,W)    â†“ Pad videos to max_T
  (C,T,H,W)          Channel avg if C>1     Pad tokens to max_L
                      Handle edge cases     Create masks
â†“ NPZ (tokens)     â†“ Ensure EOS at end
  token_ids          Clip to valid range
  real_label
```

---

## âœ¨ Features Implemented

| Feature | Details |
|---------|---------|
| **Video Normalization** | Handles (3,T,H,W), (T,H,W), (T,C,H,W), etc. â†’ (1,T,H,W) |
| **Token Processing** | EOS insertion, range clipping, empty sequence handling |
| **Batch Collation** | Dynamic padding, preserves sequence integrity |
| **Language Detection** | Unicode-based: English/Mandarin/Mixed classification |
| **Error Handling** | Graceful fallbacks, validation checks, detailed error messages |
| **Statistics** | Shape distribution, token length stats, language breakdown |
| **Validation** | Checks token IDs, EOS presence, NaN/Inf values, shapes |
| **Documentation** | Comprehensive docstrings, CLI help, guide document |

---

## ðŸš€ Quick Start

### 1. Basic Loading
```python
from cslr_preprocessing import CSLRDataset
dataset = CSLRDataset("data/test/pt", "data/test/npz")
video, tokens, label = dataset[0]
```

### 2. With DataLoader
```python
from torch.utils.data import DataLoader
from cslr_preprocessing import CSLRDataset, collate_fn

dataset = CSLRDataset("path/to/pt", "path/to/npz")
loader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)

for videos, tokens, labels in loader:
    # videos: (B, 1, T, H, W)
    # tokens: (B, L)
    # labels: List[str]
    pass
```

### 3. Create All Split Loaders
```python
from cslr_preprocessing import create_dataloaders

loaders = create_dataloaders(
    "data/train/pt", "data/train/npz",
    "data/val/pt", "data/val/npz",
    batch_size=16
)
```

### 4. Inspect Data
```bash
python scripts/data/cslr_utils.py --inspect 000_005_019
python scripts/data/cslr_utils.py --stats
python scripts/data/cslr_utils.py --validate
```

---

## ðŸ“Š Vocabulary Reference

```
Total Tokens: 41 (39 visible + 2 reserved)

Layout:
ID 0:      <blank> (padding)
ID 1:      <unk>
ID 2:      '
IDs 3-12:  0-9 (digits)
ID 13:     <space>
IDs 14-39: A-Z (letters)
ID 40:     <eos> (end-of-sequence)
```

---

## ðŸ”§ Integration Points

These scripts integrate seamlessly with:
- **Training scripts** (`obj_a_train.py`, etc.)
- **Evaluation** (`test_objectives.py`)
- **Model architectures** (ESPnet E2E Transformer)
- **Data splits** (train/val/test)

Original preprocessing logic **extracted from**:
- `scripts/train/obj_a_train.py` (VSRDataset class)
- `scripts/eval/test_objectives.py` (VSRTestDataset class)

---

## ðŸ“ Notes

- All video tensors are **float32** with normalized values
- All token sequences have **EOS token appended** automatically
- Batch padding uses **PAD_ID (0)** for both videos and tokens
- Language detection based on **Unicode ranges**:
  - Chinese: U+4E00â€“U+9FFF
  - English: ASCII letters
  - Mixed: Both present

---

## ðŸ“¦ Dependencies

```
torch
torchvision
numpy
tqdm (for progress bars)
```

Install with:
```bash
pip install torch torchvision numpy tqdm
```

---

**Created**: June 16, 2026  
**Version**: 1.0  
**Status**: Production-ready

