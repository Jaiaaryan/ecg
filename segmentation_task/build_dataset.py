"""
Build Segmentation Training Dataset
Processes all ECG images in data/train to create Sauvola binary images and multi-class masks
Usage: python build_dataset.py [--limit N] [--output_dir PATH]
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from tqdm import tqdm
import pandas as pd

# Default paths
DEFAULT_TRAIN_DIR = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\data\train"
DEFAULT_OUTPUT_DIR = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\segmentation_task\dataset"
STAGE0_WEIGHT = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\hengck23-submit-physionet\weight\stage0-last.checkpoint.pth"
STAGE1_WEIGHT = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\hengck23-submit-physionet\weight\stage1-last.checkpoint.pth"
PROCESSED_LIST_FILE = "processed_samples.txt"


def load_processed_list(output_dir):
    """Load the list of already processed samples"""
    processed_file = os.path.join(output_dir, PROCESSED_LIST_FILE)
    if not os.path.exists(processed_file):
        return set()
    
    with open(processed_file, 'r') as f:
        return set(line.strip() for line in f if line.strip())


def save_to_processed_list(output_dir, image_id):
    """Add a sample to the processed list"""
    processed_file = os.path.join(output_dir, PROCESSED_LIST_FILE)
    with open(processed_file, 'a') as f:
        f.write(f"{image_id}\n")


def is_sample_processed(image_id, processed_set):
    """Check if sample is already processed"""
    return image_id in processed_set


def find_samples(train_dir):
    """
    Find all ECG samples in training directory
    Returns list of (image_path, csv_path, sample_id) tuples
    """
    samples = []
    train_path = Path(train_dir)
    
    # Each subdirectory contains images and CSV for one sample
    for sample_dir in sorted(train_path.iterdir()):
        if not sample_dir.is_dir():
            continue
        
        sample_id = sample_dir.name
        
        # Find CSV file (should be <sample_id>.csv)
        csv_file = sample_dir / f"{sample_id}.csv"
        if not csv_file.exists():
            print(f"Warning: CSV not found for {sample_id}, skipping")
            continue
        
        # Find all PNG images in this directory
        image_files = list(sample_dir.glob("*.png"))
        
        for img_file in image_files:
            # Get image identifier (e.g., "7663343-0001")
            image_id = img_file.stem
            samples.append((str(img_file), str(csv_file), image_id))
    
    return samples


def process_sample(image_path, csv_path, image_id, output_dir):
    """
    Process single sample: rectification + mask creation
    Returns (success, sauvola_path, mask_path)
    """
    # Create output subdirectories
    images_dir = os.path.join(output_dir, "images")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    
    # Output paths
    rectified_path = os.path.join(output_dir, "temp", f"{image_id}_rectified.png")
    sauvola_path = os.path.join(images_dir, f"{image_id}.png")
    mask_path = os.path.join(masks_dir, f"{image_id}.png")
    
    os.makedirs(os.path.dirname(rectified_path), exist_ok=True)
    
    try:
        # Step 1: Rectification (produces Sauvola binary as side effect)
        cmd_rect = [
            sys.executable,
            "rectification.py",
            "--image_path", image_path,
            "--save_path", rectified_path,
            "--stage0_weight", STAGE0_WEIGHT,
            "--stage1_weight", STAGE1_WEIGHT
        ]
        
        result = subprocess.run(cmd_rect, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR in rectification: {result.stderr}")
            return False, None, None
        
        # Sauvola file is created as <rectified_path_without_ext>_sauvola.png
        expected_sauvola = rectified_path.replace(".png", "_sauvola.png")
        
        # Move Sauvola to images directory
        if os.path.exists(expected_sauvola):
            os.replace(expected_sauvola, sauvola_path)
        else:
            print(f"  ERROR: Sauvola file not found: {expected_sauvola}")
            return False, None, None
        
        # Step 2: Mask creation
        cmd_mask = [
            sys.executable,
            "create_masks.py",
            "--csv_path", csv_path,
            "--save_path", mask_path,
            "--reference_image", rectified_path,
            "--simple"
        ]
        
        result = subprocess.run(cmd_mask, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR in mask creation: {result.stderr}")
            return False, sauvola_path, None
        
        # Clean up temporary rectified image
        if os.path.exists(rectified_path):
            os.remove(rectified_path)
        
        return True, sauvola_path, mask_path
        
    except Exception as e:
        print(f"  EXCEPTION: {str(e)}")
        import traceback
        traceback.print_exc()
        return False, None, None


def main():
    parser = argparse.ArgumentParser(description='Build segmentation training dataset')
    parser.add_argument('--train_dir', type=str, default=DEFAULT_TRAIN_DIR,
                        help='Path to data/train directory')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output directory for dataset')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples to process (for testing)')
    parser.add_argument('--start_from', type=int, default=0,
                        help='Start from Nth sample (for resuming)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("ECG SEGMENTATION DATASET BUILDER")
    print("="*80)
    print(f"Train directory: {args.train_dir}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    # Load processed samples list
    processed_set = load_processed_list(args.output_dir)
    print(f"Already processed: {len(processed_set)} samples")
    
    # Find all samples
    print("Scanning for samples...")
    samples = find_samples(args.train_dir)
    print(f"Found {len(samples)} images across all samples")
    
    # Filter out already processed samples
    samples_to_process = [
        (img, csv, img_id) for img, csv, img_id in samples
        if not is_sample_processed(img_id, processed_set)
    ]
    print(f"New samples to process: {len(samples_to_process)}")
    
    # Apply limit if specified
    if args.start_from > 0:
        samples_to_process = samples_to_process[args.start_from:]
        print(f"Starting from sample {args.start_from}")
    
    if args.limit:
        samples_to_process = samples_to_process[:args.limit]
        print(f"Processing {len(samples_to_process)} samples")
    
    print()
    print("="*80)
    print("PROCESSING SAMPLES")
    print("="*80)
    
    # Process all samples
    success_count = 0
    failed_samples = []
    
    for idx, (image_path, csv_path, image_id) in enumerate(tqdm(samples_to_process, desc="Building dataset")):
        print(f"\n[{idx+1}/{len(samples_to_process)}] Processing: {image_id}")
        
        success, sauv_path, mask_path = process_sample(
            image_path, csv_path, image_id, args.output_dir
        )
        
        if success:
            success_count += 1
            # Add to processed list
            save_to_processed_list(args.output_dir, image_id)
            print(f"  ✓ Saved: {os.path.basename(sauv_path)}, {os.path.basename(mask_path)}")
        else:
            failed_samples.append(image_id)
            print(f"  ✗ Failed: {image_id}")
    
    # Summary
    print()
    print("="*80)
    print("DATASET BUILD COMPLETE")
    print("="*80)
    print(f"Samples processed this run: {len(samples_to_process)}")
    print(f"Successful this run: {success_count}")
    print(f"Failed this run: {len(failed_samples)}")
    print(f"Total processed overall: {len(processed_set) + success_count}")
    
    if failed_samples:
        print("\nFailed samples:")
        for sample in failed_samples[:20]:  # Show first 20
            print(f"  - {sample}")
        if len(failed_samples) > 20:
            print(f"  ... and {len(failed_samples) - 20} more")
    
    # Create dataset info file
    info_file = os.path.join(args.output_dir, "dataset_info.txt")
    with open(info_file, 'w') as f:
        f.write(f"ECG Segmentation Dataset\n")
        f.write(f"========================\n\n")
        f.write(f"Total samples: {success_count}\n")
        f.write(f"Image size: 2688 x 4352\n")
        f.write(f"Image type: Sauvola binarized (0=background, 255=signal)\n")
        f.write(f"Mask type: Multi-class (0=background, 64=row1, 128=row2, 192=row3, 255=row4)\n")
        f.write(f"\nDirectories:\n")
        f.write(f"  images/ - Sauvola binarized ECG images\n")
        f.write(f"  masks/  - Multi-class segmentation masks\n")
    
    print(f"\nDataset info saved to: {info_file}")
    print(f"\nDataset structure:")
    print(f"  {args.output_dir}/")
    print(f"    images/  ({success_count} files)")
    print(f"    masks/   ({success_count} files)")
    print()


if __name__ == '__main__':
    main()
