"""
Test script for sample 7663343-0001
Processes specific sample to verify pipeline functionality
"""

import os
import sys
from pathlib import Path

# Add current directory to path
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from rectification import process_image
from create_masks import create_mask_simple
from utils import load_image, create_debug_visualization
from config import STAGE0_WEIGHT, STAGE1_WEIGHT

def main():
    print("="*80)
    print("ECG SEGMENTATION PIPELINE - TEST ON SAMPLE 7663343-0001")
    print("="*80)
    
    # Input paths
    image_path = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\data\train\7663343\7663343-0001.png"
    csv_path = r"D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\data\train\7663343\7663343.csv"
    
    # Output directory
    output_dir = script_dir / "data_segmentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output paths
    rectified_path = output_dir / "7663343-0001_rectified.png"
    mask_path = output_dir / "7663343-0001_mask.png"
    debug_viz_path = output_dir / "7663343-0001_debug_visualization.png"
    
    print(f"\nInput Image: {image_path}")
    print(f"Input CSV: {csv_path}")
    print(f"Output Directory: {output_dir}")
    
    # Verify input files exist
    if not os.path.exists(image_path):
        print(f"\n✗ ERROR: Image not found: {image_path}")
        return False
    
    if not os.path.exists(csv_path):
        print(f"\n✗ ERROR: CSV not found: {csv_path}")
        return False
    
    print("\n✓ Input files verified")
    
    # Step 1: Rectification
    print("\n" + "-"*80)
    print("STEP 1: RECTIFICATION (Stage 0 + Stage 1)")
    print("-"*80)
    
    try:
        # Check if model weights exist
        if not STAGE0_WEIGHT.exists():
            print(f"\n✗ ERROR: Stage 0 weights not found: {STAGE0_WEIGHT}")
            print("Please ensure model weights are in the correct location.")
            return False
        
        if not STAGE1_WEIGHT.exists():
            print(f"\n✗ ERROR: Stage 1 weights not found: {STAGE1_WEIGHT}")
            print("Please ensure model weights are in the correct location.")
            return False
        
        print(f"Using Stage 0 weights: {STAGE0_WEIGHT}")
        print(f"Using Stage 1 weights: {STAGE1_WEIGHT}")
        
        print("\nProcessing...")
        rectified, gridpoint_xy = process_image(
            image_path=str(image_path),
            save_path=str(rectified_path),
            stage0_weight=str(STAGE0_WEIGHT),
            stage1_weight=str(STAGE1_WEIGHT),
            debug=True
        )
        
        print(f"\n✓ Rectification completed!")
        print(f"  Rectified image: {rectified_path}")
        print(f"  Image shape: {rectified.shape}")
        
    except Exception as e:
        print(f"\n✗ ERROR during rectification: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 2: Mask Creation
    print("\n" + "-"*80)
    print("STEP 2: MASK CREATION")
    print("-"*80)
    
    try:
        print("\nCreating segmentation mask...")
        mask = create_mask_simple(
            csv_path=str(csv_path),
            save_path=str(mask_path),
            reference_image_path=str(rectified_path),
            line_thickness=2
        )
        
        print(f"\n✓ Mask creation completed!")
        print(f"  Mask image: {mask_path}")
        print(f"  Mask shape: {mask.shape}")
        
    except Exception as e:
        print(f"\n✗ ERROR during mask creation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 3: Create Debug Visualization
    print("\n" + "-"*80)
    print("STEP 3: DEBUG VISUALIZATION")
    print("-"*80)
    
    try:
        print("\nCreating debug visualization...")
        
        # Load original image
        original = load_image(str(image_path))
        
        # Create visualization
        create_debug_visualization(
            original=original,
            rectified=rectified,
            mask=mask,
            save_path=str(debug_viz_path)
        )
        
        print(f"\n✓ Debug visualization created!")
        print(f"  Visualization: {debug_viz_path}")
        
    except Exception as e:
        print(f"\n✗ ERROR during visualization: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Summary
    print("\n" + "="*80)
    print("TEST COMPLETED SUCCESSFULLY ✓")
    print("="*80)
    
    print("\nOutput Files:")
    print(f"  1. Rectified Image:  {rectified_path}")
    print(f"  2. Segmentation Mask: {mask_path}")
    print(f"  3. Debug Visualization: {debug_viz_path}")
    print(f"\nDebug Files (intermediate results):")
    debug_dir = output_dir / "debug"
    if debug_dir.exists():
        debug_files = list(debug_dir.glob("*"))
        for f in debug_files:
            print(f"  - {f.name}")
    
    print("\n" + "="*80)
    print("REVIEW THE OUTPUTS:")
    print("="*80)
    print("1. Check rectified image - should show straightened ECG with corrected grid")
    print("2. Check mask - should show white ECG signal lines on black background")
    print("3. Check debug visualization - shows original, rectified, mask, and overlay")
    print("\nAll files are in: data_segmentation/")
    
    return True


if __name__ == '__main__':
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
