# 🏥 ECG Segmentation Task - Complete System Overview

## 📋 What We Built

A **modular, command-line accessible pipeline** for ECG image processing that:
1. ✅ Performs Stage 0 & 1 rectification on ECG images
2. ✅ Creates segmentation masks from ground truth CSV data
3. ✅ Doesn't modify any stable code in `hengck23-submit-physionet/`
4. ✅ Can be called via command line for each module
5. ✅ Provides a main orchestrator for automated batch processing

## 📁 Complete File Structure

```
segmentation_task/
│
├── 🎯 Core Modules (Command-Line Accessible)
│   ├── rectification.py      # Stage 0+1 rectification
│   ├── create_masks.py        # Mask generation from CSV
│   └── main.py                # Main orchestrator
│
├── ⚙️ Configuration & Utilities
│   ├── config.py              # All settings in one place
│   ├── utils.py               # Helper functions
│   └── __init__.py            # Package initialization
│
├── 🧪 Testing & Batch Processing
│   ├── test_pipeline.py       # Quick test script
│   └── batch_process.py       # Batch processing with filters
│
├── 📚 Documentation
│   ├── README.md              # Full documentation
│   ├── QUICK_START.md         # Quick start guide
│   ├── PROJECT_SUMMARY.md     # Project overview
│   ├── EXAMPLES.md            # 20+ usage examples
│   └── OVERVIEW.md            # This file
│
├── 📝 Data Files
│   ├── requirements.txt       # Python dependencies
│   └── sample_list.txt        # Example sample list
│
└── 📂 Output Directories (Created at runtime)
    ├── output/                # Rectified images
    ├── masks/                 # Segmentation masks
    ├── test_output/           # Test outputs
    └── test_masks/            # Test masks
```

## 🎯 Key Design Principles

### 1. **Modularity**
Each script works independently:
- `rectification.py` can be called standalone
- `create_masks.py` can be called standalone
- `main.py` orchestrates both via subprocess calls

### 2. **Command-Line Interface**
All modules accessible via CLI:
```bash
python rectification.py --image_path input.png --save_path output.png
python create_masks.py --csv_path data.csv --save_path mask.png
python main.py --sample_id 1006427285 --source 0001
```

### 3. **No Modifications to Stable Code**
- Imports from `hengck23-submit-physionet/` but doesn't modify
- Uses existing model weights
- Can be removed without affecting main pipeline

### 4. **Batch Processing Ready**
Multiple ways to process data:
- Single sample
- Sample list from file
- All samples with limit
- Filtered by SNR score

### 5. **Debug Support**
Debug mode saves intermediate results:
- Stage 0 normalized images
- Gridpoint mappings
- Debug visualizations

## 🔧 Core Functionality

### Module 1: rectification.py

**Input**: Original ECG image (any size)
**Output**: Rectified ECG image (1700x2200)

**Process**:
```
Original Image
    ↓
Stage 0: Rotation Detection & Keypoint Extraction
    ↓
Normalized Image (1152x1440)
    ↓
Stage 1: Grid Detection & Rectification
    ↓
Rectified Image (1700x2200)
```

**Usage**:
```bash
python rectification.py \
    --image_path ../data/train/1006427285/1006427285-0001.png \
    --save_path ./output/rectified.png \
    --debug
```

### Module 2: create_masks.py

**Input**: Ground truth CSV + (optional) reference image
**Output**: Binary segmentation mask

**Process**:
```
Ground Truth CSV (12 leads)
    ↓
Parse ECG Signals
    ↓
Layout in Standard Format (3x4 grid + rhythm)
    ↓
Draw Signals as White Lines
    ↓
Binary Mask (white signals, black background)
```

**Usage**:
```bash
python create_masks.py \
    --csv_path ../data/train/1006427285/1006427285.csv \
    --save_path ./masks/mask.png \
    --reference_image ./output/rectified.png \
    --simple
```

### Module 3: main.py

**Input**: Sample ID(s) or sample list
**Output**: Rectified images + masks + summary

**Process**:
```
Sample Input
    ↓
Call rectification.py via subprocess
    ↓
Rectified Image Saved
    ↓
Call create_masks.py via subprocess
    ↓
Mask Saved
    ↓
Generate Summary CSV
```

**Usage**:
```bash
# Single
python main.py --sample_id 1006427285 --source 0001

# List
python main.py --sample_list samples.txt

# All
python main.py --process_all --limit 100
```

## 📊 Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      INPUT DATA                                  │
│  ┌──────────────────┐         ┌──────────────────┐             │
│  │ ECG Image        │         │ Ground Truth CSV │             │
│  │ (any size)       │         │ (12 leads)       │             │
│  └────────┬─────────┘         └────────┬─────────┘             │
└───────────┼──────────────────────────────┼──────────────────────┘
            │                              │
            ▼                              │
┌─────────────────────────────────────────┤
│  STAGE 0: Rotation & Normalization      │
│  • Detect keypoints                     │
│  • Determine rotation                   │
│  • Apply homography                     │
│  Output: 1152x1440                      │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  STAGE 1: Grid Rectification            │
│  • Detect grid lines                    │
│  • Map grid intersections               │
│  • Apply rectification                  │
│  Output: 1700x2200                      │
└─────────────────┬───────────────────────┘
                  │
                  ├──────────────────────────────┐
                  ▼                              ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│  RECTIFIED IMAGE             │  │  SEGMENTATION MASK           │
│  • 1700x2200 pixels          │  │  • 1700x2200 pixels          │
│  • Corrected grid            │  │  • White signal lines        │
│  • Ready for segmentation    │  │  • Black background          │
│  Saved in: output/           │  │  • Aligned with rectified    │
│                              │  │  Saved in: masks/            │
└──────────────────────────────┘  └──────────────────────────────┘
```

## 🚀 Getting Started

### Step 1: Install Dependencies
```bash
cd segmentation_task
pip install -r requirements.txt
```

### Step 2: Run Quick Test
```bash
python test_pipeline.py
```
This will:
- ✓ Check model weights exist
- ✓ Find a test sample
- ✓ Run full pipeline
- ✓ Create debug visualization
- ✓ Show you example commands

### Step 3: Process Your Data
```bash
# Option A: Single sample
python main.py --sample_id 1006427285 --source 0001

# Option B: Multiple samples
python main.py --sample_list sample_list.txt

# Option C: Batch process
python batch_process.py --limit 100
```

## 📖 Documentation Guide

Choose your documentation based on your needs:

| Document | When to Use |
|----------|-------------|
| **OVERVIEW.md** (this file) | First-time overview, understand system architecture |
| **QUICK_START.md** | Want to start using immediately with minimal reading |
| **README.md** | Comprehensive documentation, all features and options |
| **PROJECT_SUMMARY.md** | Project background, rationale, and technical details |
| **EXAMPLES.md** | 20+ real-world usage examples with commands |

## 🎓 Common Workflows

### Workflow 1: Generate Training Dataset
```bash
# Generate rectified images and masks for all samples
python batch_process.py \
    --results_csv ../train_data_all_predictions_state/results.csv \
    --output_dir ./training_images \
    --mask_dir ./training_masks \
    --limit 1000

# Now use these for training a segmentation model
```

### Workflow 2: Debug Poor SNR Sample
```bash
# Process specific sample with debug mode
python main.py --sample_id 1234567890 --source 0001 --debug

# Check intermediate results in output/debug/
# Analyze where the pipeline may have issues
```

### Workflow 3: Rectify Images Only
```bash
# If you only need rectified images, not masks
python rectification.py \
    --image_path input.png \
    --save_path output.png
```

### Workflow 4: Create Masks Only
```bash
# If you already have rectified images
python create_masks.py \
    --csv_path data.csv \
    --save_path mask.png \
    --reference_image rectified.png
```

## 🔍 Quality Assurance

The pipeline includes several quality checks:

1. **Model Weight Verification**: Checks if weights exist before processing
2. **Input Validation**: Verifies image and CSV files exist
3. **Debug Mode**: Saves intermediate results for inspection
4. **Summary Report**: Generates CSV with success/failure status
5. **Visual Verification**: Creates debug visualizations

## 🎯 Next Steps After Setup

1. **Test on Sample Data**:
   ```bash
   python test_pipeline.py
   ```

2. **Process Small Batch**:
   ```bash
   python main.py --process_all --limit 10
   ```

3. **Review Results**:
   - Check `output/` for rectified images
   - Check `masks/` for segmentation masks
   - Review `output/processing_results.csv`

4. **Generate Full Dataset**:
   ```bash
   python batch_process.py --limit 1000
   ```

5. **Train Segmentation Model**:
   - Use images from `output/` as inputs
   - Use masks from `masks/` as labels
   - Train U-Net or similar architecture

6. **Evaluate Improvements**:
   - Compare SNR with existing results
   - Identify samples with biggest improvements

## 🤝 Integration with Existing Pipeline

This module **does not replace** your existing pipeline. Instead:

1. **Standalone Use**: Generate training data for segmentation model
2. **Parallel Development**: Develop improved segmentation while main pipeline runs
3. **A/B Testing**: Compare results between old and new segmentation
4. **Gradual Integration**: Once proven better, integrate into main pipeline

## 💡 Design Rationale

### Why Modular?
- Easy to test individual components
- Can use each module independently
- Simple to debug issues
- Flexible integration options

### Why Command-Line?
- Easy automation with shell scripts
- No GUI dependencies
- Works on servers
- Scriptable and repeatable

### Why Not Modify Stable Code?
- Preserves working system
- Safe experimentation
- Easy rollback
- Parallel development

### Why This Approach for Masks?
- Matches rectified image dimensions
- Aligned for proper training
- Binary masks simplify segmentation
- Ground truth provides perfect labels

## 📊 Expected Impact

By using this pipeline to train a segmentation model:

1. **Improved SNR**: Better signal extraction → higher SNR
2. **Reduced Artifacts**: Cleaner segmentation → less noise
3. **Consistent Performance**: Trained model → uniform quality
4. **Faster Processing**: Optimized segmentation → quicker inference

Current results show SNR around 20-24. Goal is to improve to 25+.

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Model weights not found | Check paths in `config.py` or specify with `--stage0_weight` and `--stage1_weight` |
| Out of memory | Process smaller batches with `--limit` |
| Masks don't align | Always use `--reference_image` when creating masks |
| CSV format error | Verify CSV has columns: I, II, III, aVR, aVL, aVF, V1-V6 |
| No samples found | Check `--data_dir` points to correct location |

## 📞 Support

1. **Quick Questions**: Check QUICK_START.md
2. **Usage Examples**: See EXAMPLES.md
3. **Full Details**: Read README.md
4. **Project Context**: Review PROJECT_SUMMARY.md
5. **Test First**: Run `test_pipeline.py`

## ✅ Checklist

Before starting:
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Model weights in correct location
- [ ] Data directory accessible
- [ ] Test pipeline runs successfully (`python test_pipeline.py`)

Ready to process:
- [ ] Understand module structure
- [ ] Read QUICK_START.md or EXAMPLES.md
- [ ] Choose processing method (single/list/batch)
- [ ] Run with small sample first

Ready for training:
- [ ] Generated sufficient training data
- [ ] Verified image-mask alignment
- [ ] Reviewed sample quality
- [ ] Ready to train segmentation model

## 🎉 You're Ready!

Your segmentation task pipeline is complete and ready to use. Start with:

```bash
python test_pipeline.py
```

Then proceed based on your needs using the documentation provided.

Happy processing! 🚀
