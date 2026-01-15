"""
ECG Segmentation Task Pipeline
Modular system for ECG image rectification and segmentation mask creation
"""

__version__ = "1.0.0"
__author__ = "ECG Kaggle Team"

# Import main components
from .config import *
from .utils import *

# Module exports
__all__ = [
    'rectification',
    'create_masks',
    'main',
    'config',
    'utils'
]
