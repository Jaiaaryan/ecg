"""
Configuration settings for ECG segmentation task pipeline
"""

import os
from pathlib import Path

# Get project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data" / "train"

# Model weights
HENGCK_DIR = PROJECT_ROOT / "hengck23-submit-physionet"
STAGE0_WEIGHT = HENGCK_DIR / "weight" / "stage0-last.checkpoint.pth"
STAGE1_WEIGHT = HENGCK_DIR / "weight" / "stage1-last.checkpoint.pth"

# Image dimensions
STAGE0_HEIGHT = 1152
STAGE0_WIDTH = 1440
STAGE1_HEIGHT = 1700
STAGE1_WIDTH = 2200

# ECG parameters
SAMPLING_RATE = 1000  # Hz
PIXELS_PER_MV = 200   # pixels per mV
PIXELS_PER_SEC = 200  # pixels per second

# Lead names
LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# Standard 12-lead ECG layout (4 columns x 3 rows)
LEAD_LAYOUT_STANDARD = [
    ['I', 'aVR', 'V1', 'V4'],
    ['II', 'aVL', 'V2', 'V5'],
    ['III', 'aVF', 'V3', 'V6']
]

# Mask creation parameters
MASK_LINE_THICKNESS = 2
MASK_TOP_MARGIN = 150
MASK_BOTTOM_MARGIN = 250
MASK_LEFT_MARGIN = 150
MASK_RIGHT_MARGIN = 100

# Label mapping
LEAD_NAME_TO_LABEL = {
    'None': 0,
    'I': 1,
    'aVR': 2,
    'V1': 3,
    'V4': 4,
    'II': 5,
    'aVL': 6,
    'V2': 7,
    'V5': 8,
    'III': 9,
    'aVF': 10,
    'V3': 11,
    'V6': 12,
    'II-rhythm': 13,
}

LABEL_TO_LEAD_NAME = {v: k for k, v in LEAD_NAME_TO_LABEL.items()}
