"""
ECG Segmentation Mask Creation Module
Creates binary masks from ground truth CSV files for segmentation training
Usage: python create_masks.py --csv_path <path> --save_path <path> [--size HEIGHT WIDTH]
"""

import argparse
import os
import cv2
import numpy as np
import pandas as pd


# ECG grid parameters (standard)
PIXELS_PER_MV = 200  # pixels per mV (40mm/mV at 5mm/pixel)
PIXELS_PER_SEC = 200  # pixels per second (200mm/s at 1mm/pixel)
SAMPLING_RATE = 1000  # Hz (from results.csv)

# Lead positions on standard ECG (rows and columns)
# Standard 12-lead ECG layout
LEAD_LAYOUT = {
    'I': (0, 0, 2500),    # Row 0, Column 0, Duration in samples
    'II': (1, 0, 2500),
    'III': (2, 0, 2500),
    'aVR': (0, 1, 2500),
    'aVL': (1, 1, 2500),
    'aVF': (2, 1, 2500),
    'V1': (0, 2, 2500),
    'V2': (1, 2, 2500),
    'V3': (2, 2, 2500),
    'V4': (0, 3, 2500),
    'V5': (1, 3, 2500),
    'V6': (2, 3, 2500),
}


def create_mask_from_csv(csv_path, save_path, image_height=1700, image_width=2200, 
                         line_thickness=3, scale_factor=1.0):
    """
    Create a binary segmentation mask from ECG ground truth CSV
    
    Args:
        csv_path: Path to CSV file with ECG signal data
        save_path: Path to save the mask image
        image_height: Height of output mask
        image_width: Width of output mask
        line_thickness: Thickness of ECG signal line in mask
        scale_factor: Scale factor for signal amplitude
    """
    print(f"Creating mask from: {csv_path}")
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Create blank mask
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    
    # Calculate grid spacing
    num_rows = 4  # 4 rows of leads (3 standard rows + 1 rhythm strip)
    num_cols = 3  # 3 columns for first 3 rows
    
    # Margins
    top_margin = 100
    bottom_margin = 100
    left_margin = 100
    right_margin = 100
    
    # Available space
    available_height = image_height - top_margin - bottom_margin
    available_width = image_width - left_margin - right_margin
    
    # Each lead gets equal vertical space
    row_height = available_height // num_rows
    col_width = available_width // num_cols
    
    # Vertical offset for signal baseline (middle of each row)
    baseline_offset = row_height // 2
    
    # Process each lead
    for lead_name, (row, col, duration) in LEAD_LAYOUT.items():
        if lead_name not in df.columns:
            print(f"Warning: {lead_name} not found in CSV")
            continue
        
        signal = df[lead_name].values
        
        # Remove NaN values
        signal = signal[~np.isnan(signal)]
        
        if len(signal) == 0:
            print(f"Warning: {lead_name} has no valid data")
            continue
        
        # Get the actual duration (may be less than expected)
        actual_duration = min(len(signal), duration)
        signal = signal[:actual_duration]
        
        # Calculate position
        y_base = top_margin + row * row_height + baseline_offset
        x_start = left_margin + col * col_width
        
        # Calculate horizontal scale (pixels per sample)
        pixels_per_sample = (col_width - 50) / actual_duration  # Leave some margin
        
        # Calculate vertical scale (pixels per unit)
        # Assuming signal is in mV
        signal_range = np.max(signal) - np.min(signal)
        if signal_range > 0:
            vertical_scale = (row_height - 100) / signal_range * scale_factor
        else:
            vertical_scale = 100
        
        # Normalize signal to pixel coordinates
        signal_mean = np.mean(signal)
        points = []
        for i, value in enumerate(signal):
            x = int(x_start + i * pixels_per_sample)
            y = int(y_base - (value - signal_mean) * vertical_scale)
            
            # Clamp to image bounds
            y = max(0, min(image_height - 1, y))
            x = max(0, min(image_width - 1, x))
            
            points.append([x, y])
        
        # Draw the signal as connected lines
        if len(points) > 1:
            points = np.array(points, dtype=np.int32)
            cv2.polylines(mask, [points], isClosed=False, color=255, thickness=line_thickness)
    
    # Save mask
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, mask)
    print(f"Saved mask: {save_path}")
    
    return mask


def create_mask_simple(csv_path, save_path, reference_image_path=None, 
                       image_height=1700, image_width=2200, line_thickness=2):
    """
    Create mask matching the actual pipeline's signal layout from ecg-streamlined-inference.ipynb
    Uses exact positions and scales from the working stage2 pipeline
    
    Args:
        csv_path: Path to CSV file with ECG signal data
        save_path: Path to save the mask image
        reference_image_path: Optional path to rectified image for size reference
        image_height: Height of output mask (default 1700)
        image_width: Width of output mask (default 2200)
        line_thickness: Thickness of ECG signal line in mask
    """
    print(f"Creating mask from: {csv_path}")
    
    # If reference image provided, use its dimensions
    if reference_image_path and os.path.exists(reference_image_path):
        ref_img = cv2.imread(reference_image_path, cv2.IMREAD_GRAYSCALE)
        if ref_img is not None:
            image_height, image_width = ref_img.shape[:2]
            print(f"Using reference image dimensions: {image_width}x{image_height}")
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Crop and scale parameters
    crop_top = 356
    crop_width = 2176
    y_scale = 3.0  # Vertical scale for better mV sensitivity
    x_scale = 2.0  # Horizontal scale
    
    # Create mask at FINAL scaled dimensions (draw directly at high resolution)
    # Need height divisible by 32: closest to (1696-356)*3 = 4020 is 4032
    final_height = 4032  # Divisible by 32: 4032 = 32 * 126
    final_width = 4352   # Divisible by 32: 4352 = 32 * 136
    mask = np.zeros((final_height, final_width), dtype=np.uint8)
    
    # Exact parameters from ecg-streamlined-inference.ipynb stage2
    # Signal region in ORIGINAL coordinates: y: 0-1696, x: 0-2176
    x0, x1 = 0, crop_width
    y0, y1 = 0, 1696
    
    # Row baseline positions (zero mV lines) in original coordinates
    zero_mv_orig = [703.5, 987.5, 1271.5, 1531.5]
    
    # Adjust baselines for cropping and scaling to FINAL coordinates
    zero_mv = [(y - crop_top) * y_scale for y in zero_mv_orig]
    
    # Pixels per millivolt (scaled for high resolution)
    mv_to_pixel = 78.8 * y_scale
    
    # Time range in the coordinate system (after resize to 4352 width)
    # Signals span from t0 to t1 in scaled coordinates
    t0, t1 = 235, 4161
    signal_width = t1 - t0  # 3926 pixels for the signal
    
    # Map to scaled output coordinates
    # Original: signal_width in 2176 space = 3926 * 2176 / 4352 = 1963
    # Scaled: multiply by x_scale (2×)
    signal_width_final = int((signal_width * crop_width / 4352) * x_scale)
    t0_final = int((t0 * crop_width / 4352) * x_scale) + 3  # Add 3 pixel shift to align with Sauvola
    
    # Standard 12-lead layout: 4 rows with 4 leads each (2.5s segments)
    # Plus full 10s Lead II rhythm strip on row 4
    # Note: Row 1 uses SHORT Lead II (2.5s), Row 3 uses FULL Lead II (10s)
    leads_layout = [
        ['I', 'aVR', 'V1', 'V4'],      # Row 0 at y=703.5
        ['II', 'aVL', 'V2', 'V5'],     # Row 1 at y=987.5  (short II segment - 2.5s ONLY)
        ['III', 'aVF', 'V3', 'V6'],    # Row 2 at y=1271.5
        # Row 3 at y=1531.5 is the full Lead II rhythm strip (10s)
    ]
    
    # Class values for each row (for multi-class segmentation)
    # Row 0: class 1 (value 64), Row 1: class 2 (value 128), 
    # Row 2: class 3 (value 192), Row 3: class 4 (value 255)
    row_class_values = [64, 128, 192, 255]
    
    # Process first 3 rows (2.5s segments)
    for row_idx, row_leads in enumerate(leads_layout):
        y_baseline = zero_mv[row_idx]
        row_class = row_class_values[row_idx]  # Different class for each row
        
        for col_idx, lead_name in enumerate(row_leads):
            if lead_name not in df.columns:
                continue
            
            signal = df[lead_name].values
            signal = signal[~np.isnan(signal)]
            
            if len(signal) == 0:
                continue
            
            # CRITICAL: Use the ACTUAL signal length from CSV for each lead
            # Short leads (like Lead II in row 1) are 1250 samples (~2.5s)
            # Regular leads are 1250 samples (2.5s)
            # DO NOT use full 10s Lead II data here - that's only for row 4
            segment_length = len(signal)
            # Safety cap: don't exceed 1250 samples for these rows
            if segment_length > 1250:
                signal = signal[:1250]
                segment_length = 1250
            
            # Horizontal position: divide signal_width into 4 columns
            col_width = signal_width_final // 4
            x_start = t0_final + col_idx * col_width
            
            # Horizontal scale: pixels per sample
            x_scale_signal = col_width / segment_length
            
            # Draw signal
            points = []
            for i, val in enumerate(signal):
                x = int(x_start + i * x_scale_signal)
                # Invert y: signal goes down from baseline for positive mV
                y = int(y_baseline - val * mv_to_pixel)
                
                # Clamp to valid region (in final coordinates)
                y = np.clip(y, 0, final_height - 1)
                x = np.clip(x, 0, final_width - 1)
                points.append([x, y])
            
            if len(points) > 1:
                points = np.array(points, dtype=np.int32)
                cv2.polylines(mask, [points], isClosed=False, color=row_class, thickness=line_thickness)
    
    # Add full 10s Lead II rhythm strip on row 4
    if 'II' in df.columns:
        signal = df['II'].values
        signal = signal[~np.isnan(signal)]
        
        if len(signal) > 0:
            # Use full length (up to 10 seconds = 5000 samples)
            rhythm_length = min(len(signal), 5000)
            signal = signal[:rhythm_length]
            
            y_baseline = zero_mv[3]  # Row 4 baseline
            x_start = t0_final
            row_class = row_class_values[3]  # Row 4 is class 4 (value 255)
            
            # Scale to fit full signal width
            x_scale_rhythm = signal_width_final / rhythm_length
            
            points = []
            for i, val in enumerate(signal):
                x = int(x_start + i * x_scale_rhythm)
                y = int(y_baseline - val * mv_to_pixel)
                
                y = np.clip(y, 0, final_height - 1)
                x = np.clip(x, 0, final_width - 1)
                points.append([x, y])
            
            if len(points) > 1:
                points = np.array(points, dtype=np.int32)
                cv2.polylines(mask, [points], isClosed=False, color=row_class, thickness=line_thickness)
    
    # Mask is already at final resolution, just save it
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, mask)
    print(f"Saved mask (high-res: {mask.shape[0]}×{mask.shape[1]}, multi-class): {save_path}")
    
    return mask


def main():
    parser = argparse.ArgumentParser(description='Create ECG segmentation masks from ground truth')
    parser.add_argument('--csv_path', type=str, required=True, help='Path to ground truth CSV file')
    parser.add_argument('--save_path', type=str, required=True, help='Path to save mask image')
    parser.add_argument('--reference_image', type=str, default=None, 
                        help='Optional: Path to rectified ECG image for size reference')
    parser.add_argument('--height', type=int, default=1700, help='Mask height (default: 1700)')
    parser.add_argument('--width', type=int, default=2200, help='Mask width (default: 2200)')
    parser.add_argument('--line_thickness', type=int, default=2, help='Line thickness for ECG signal')
    parser.add_argument('--simple', action='store_true', help='Use simple mask creation method')
    
    args = parser.parse_args()
    
    if args.simple or args.reference_image:
        create_mask_simple(
            args.csv_path, 
            args.save_path, 
            reference_image_path=args.reference_image,
            image_height=args.height,
            image_width=args.width,
            line_thickness=args.line_thickness
        )
    else:
        create_mask_from_csv(
            args.csv_path,
            args.save_path,
            image_height=args.height,
            image_width=args.width,
            line_thickness=args.line_thickness
        )


if __name__ == '__main__':
    main()
