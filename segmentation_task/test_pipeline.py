"""
Quick test script to verify the segmentation pipeline
Tests on a single sample to ensure everything works
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    get_sample_info, 
    verify_model_weights,
    load_image,
    visualize_mask_overlay,
    create_debug_visualization
)
from config import STAGE0_WEIGHT, STAGE1_WEIGHT, DATA_DIR


def test_pipeline():
    """Test the pipeline on a single sample"""
    
    print("="*80)
    print("ECG SEGMENTATION PIPELINE - QUICK TEST")
    print("="*80)
    
    # Check model weights
    print("\n1. Checking model weights...")
    success, message = verify_model_weights(STAGE0_WEIGHT, STAGE1_WEIGHT)
    if success:
        print(f"   ✓ {message}")
    else:
        print(f"   ✗ {message}")
        print("\n   Please ensure model weights are in the correct location:")
        print(f"   - Stage 0: {STAGE0_WEIGHT}")
        print(f"   - Stage 1: {STAGE1_WEIGHT}")
        return False
    
    # Check data directory
    print("\n2. Checking data directory...")
    if not DATA_DIR.exists():
        print(f"   ✗ Data directory not found: {DATA_DIR}")
        return False
    
    # Find first sample
    sample_dirs = [d for d in DATA_DIR.iterdir() if d.is_dir()]
    if not sample_dirs:
        print(f"   ✗ No sample directories found in {DATA_DIR}")
        return False
    
    sample_dir = sample_dirs[0]
    sample_id = sample_dir.name
    print(f"   ✓ Found sample: {sample_id}")
    
    # Get sample info
    print("\n3. Getting sample information...")
    info = get_sample_info(DATA_DIR, sample_id)
    
    if not info['exists']:
        print(f"   ✗ Sample directory not found")
        return False
    
    print(f"   Sample ID: {info['sample_id']}")
    print(f"   Images found: {len(info['images'])}")
    print(f"   CSV found: {'Yes' if info['csv_path'] else 'No'}")
    
    if not info['images']:
        print(f"   ✗ No images found for this sample")
        return False
    
    if not info['csv_path']:
        print(f"   ✗ No CSV found for this sample")
        return False
    
    # Test on first image
    image_name = info['images'][0]
    source = image_name.split('-')[-1].replace('.png', '')
    
    print(f"\n4. Testing pipeline on {sample_id}-{source}...")
    print(f"   Image: {image_name}")
    
    # Import main pipeline
    from main import SegmentationPipeline
    
    # Create pipeline
    output_dir = Path(__file__).parent / "test_output"
    mask_dir = Path(__file__).parent / "test_masks"
    
    pipeline = SegmentationPipeline(
        data_dir=DATA_DIR,
        output_dir=output_dir,
        mask_dir=mask_dir,
        debug=True
    )
    
    # Process sample
    print("\n   Running pipeline...")
    result = pipeline.process_sample(sample_id, source)
    
    # Check result
    print("\n5. Checking results...")
    if result['status'] == 'success':
        print(f"   ✓ Pipeline completed successfully!")
        print(f"   Rectified image: {result['rectified_path']}")
        print(f"   Mask image: {result['mask_path']}")
        
        # Create debug visualization
        print("\n6. Creating debug visualization...")
        try:
            original = load_image(str(sample_dir / image_name))
            rectified = load_image(result['rectified_path'])
            mask = load_image(result['mask_path'], color_mode='GRAY')
            
            debug_vis_path = output_dir / "debug_visualization.png"
            create_debug_visualization(original, rectified, mask, str(debug_vis_path))
            print(f"   ✓ Debug visualization: {debug_vis_path}")
        except Exception as e:
            print(f"   ! Could not create visualization: {e}")
        
        print("\n" + "="*80)
        print("TEST PASSED ✓")
        print("="*80)
        print("\nYou can now run the pipeline on multiple samples using:")
        print(f"  python main.py --sample_id {sample_id} --source {source}")
        print(f"  python main.py --sample_list sample_list.txt")
        print(f"  python main.py --process_all --limit 10")
        
        return True
    else:
        print(f"   ✗ Pipeline failed: {result['error']}")
        print("\n" + "="*80)
        print("TEST FAILED ✗")
        print("="*80)
        return False


if __name__ == '__main__':
    try:
        success = test_pipeline()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
