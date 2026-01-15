"""
ECG Image Rectification Module
Performs Stage 0 (rotation/normalization) and Stage 1 (grid rectification) processing
Usage: python rectification.py --image_path <path> --save_path <path> [--debug]
"""

import sys
import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import cc3d

# Add parent hengck23 directory to path
HENGCK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hengck23-submit-physionet')
sys.path.insert(0, HENGCK_DIR)

# Add postprocess directory to path for Sauvola binarization
POSTPROCESS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'postprocess')
sys.path.insert(0, POSTPROCESS_DIR)

from stage0_model import Net as Stage0Net
from stage1_model import Net as Stage1Net
from scipy.interpolate import griddata
from thresholding import sauvola_binarize

# Constants
HEIGHT, WIDTH = 1152, 1440
LEAD_NAME_TO_LABEL = {
    'None': 0, 'I': 1, 'aVR': 2, 'V1': 3, 'V4': 4,
    'II': 5, 'aVL': 6, 'V2': 7, 'V5': 8,
    'III': 9, 'aVF': 10, 'V3': 11, 'V6': 12,
    'II-rhythm': 13,
}
LABEL_TO_LEAD_NAME = {v: k for k, v in LEAD_NAME_TO_LABEL.items()}


def ROUND(x):
    """Round to integer"""
    if isinstance(x, list):
        return [int(round(xx)) for xx in x]
    else:
        return int(round(x))


def contrast_stretch_0_255(img: np.ndarray) -> np.ndarray:
    """
    Contrast-stretch to [0,255] by subtracting min and scaling by (max-min).
    Works for grayscale (H,W) or color (H,W,C). Returns uint8.
    """
    x = img.astype(np.float32, copy=False)
    mn = float(x.min())
    mx = float(x.max())
    if mx <= mn + 1e-12:
        return np.zeros_like(img, dtype=np.uint8)

    x = (x - mn) * (255.0 / (mx - mn))
    return np.clip(x, 0, 255).astype(np.uint8)


def load_net_stage0(checkpoint_path):
    """Load Stage 0 model for keypoint detection"""
    net = Stage0Net()
    f = torch.load(checkpoint_path, map_location='cpu')
    state_dict = f['state_dict']
    net.load_state_dict(state_dict, strict=False)
    net.eval()
    net.output_type = ['infer']
    return net


def load_net_stage1(checkpoint_path):
    """Load Stage 1 model for grid detection"""
    net = Stage1Net()
    f = torch.load(checkpoint_path, map_location='cpu')
    state_dict = f['state_dict']
    net.load_state_dict(state_dict, strict=False)
    net.eval()
    net.output_type = ['infer']
    return net


def image_to_batch_stage0(image):
    """Prepare image batch for Stage 0 inference"""
    H, W = image.shape[:2]
    scale = WIDTH / W
    
    simage = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sH, sW = simage.shape[:2]
    pH = int(sH // 32) * 32 + 32
    pW = int(sW // 32) * 32 + 32
    padded = np.pad(simage, [[0, pH - sH], [0, pW - sW], [0, 0]], mode='constant', constant_values=0)
    
    image0 = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).unsqueeze(0)
    batch = {
        'image': [image0],
        'tta': [0],
        'scale': scale,
        'sW': sW,
        'sH': sH,
        'W': W,
        'H': H
    }
    
    # Add TTA augmentations
    for tta in [1, 2, 3]:
        if tta == 1:
            image1 = torch.flip(image0, [2]).contiguous()
        elif tta == 2:
            image1 = torch.flip(image0, [3]).contiguous()
        elif tta == 3:
            image1 = torch.flip(image0, [2, 3]).contiguous()
        batch['image'].append(image1)
        batch['tta'].append(tta)
    
    batch['image'] = torch.cat(batch['image'])
    return batch


def marker_to_keypoint(image, orientation, marker, scale):
    """Extract keypoints from marker prediction"""
    orientation = orientation.data.cpu().numpy().reshape(-1)
    marker = marker.permute(0, 2, 3, 1).float().data.cpu().numpy()[0]
    
    k = orientation.argmax()
    if k != 0:
        if k <= 3:
            k = -k
        else:
            print(f'k={k} rotation unknown')
    
    marker = np.rot90(marker, k, axes=(0, 1))
    keypoint = []
    thresh = marker.argmax(-1)
    
    for label in [2, 3, 4, 6, 7, 8, 10, 11, 12]:
        cc = cc3d.connected_components(thresh == label)
        stats = cc3d.statistics(cc)
        center = stats['centroids'][1:]
        area = stats['voxel_counts'][1:]
        argsort = np.argsort(area)[::-1]
        center = center[argsort]
        area = area[argsort]
        
        # Default (missing point)
        center = np.append(center, [[0, 0]], axis=0)
        area = np.append(area, [1], axis=0)
        
        # Choose top 1 only
        for (y, x), a in zip(center[:1], area[:1]):
            leadname = LABEL_TO_LEAD_NAME[label]
            x, y = x / scale, y / scale
            keypoint.append([x, y, label, leadname])
    
    return keypoint, k


def output_to_predict_stage0(image, batch, output):
    """Process Stage 0 output to get rotated image and keypoints"""
    marker = 0
    orientation = 0
    
    num_tta = len(batch['tta'])
    sH, sW = batch['sH'], batch['sW']
    scale = batch['scale']
    
    for b in range(num_tta):
        tta = batch['tta'][b]
        mk = output['marker'][[b]]
        on = output['orientation'][b]
        
        if tta == 1:
            mk = torch.flip(mk, [2]).contiguous()
            on = on[[4, 5, 6, 7, 0, 1, 2, 3]]
        elif tta == 2:
            mk = torch.flip(mk, [3]).contiguous()
            on = on[[6, 7, 4, 5, 2, 3, 0, 1]]
        elif tta == 3:
            mk = torch.flip(mk, [2, 3]).contiguous()
            on = on[[2, 3, 0, 1, 6, 7, 4, 5]]
        
        orientation += on
        marker += mk[..., :sH, :sW]
    
    marker = marker / num_tta
    orientation = orientation / num_tta
    keypoint, k = marker_to_keypoint(image, orientation, marker, scale)
    rotated = np.ascontiguousarray(np.rot90(image, k, axes=(0, 1)))
    return rotated, keypoint


def make_ref_point():
    """Create reference points for normalization"""
    gridpoint0001_xy = np.load(os.path.join(HENGCK_DIR, '640106434-0001.gridpoint_xy.npy'))
    h0001, w0001 = 1700, 2200
    ref_pt = []
    for j, i in [[19, 3], [26, 3], [33, 3]]:
        x, y = gridpoint0001_xy[j, i + 13]
        ref_pt.append([x, y])
        x, y = gridpoint0001_xy[j, i + 25]
        ref_pt.append([x, y])
        x, y = gridpoint0001_xy[j, i + 38]
        ref_pt.append([x, y])
    
    ref_pt = np.array(ref_pt, np.float32)
    scale = 1280 / w0001
    ref_pt = ref_pt * [[scale, scale]]
    shift = (1440 - 1280) / 2
    ref_pt = ref_pt + [[shift, shift]] + [[-6, +10]]
    return ref_pt


REF_PT9 = make_ref_point()


def normalise_image(image, pt9, ref_pt9=REF_PT9):
    """Normalize image using homography"""
    pt9 = np.array(pt9, np.float32)
    homo, match = cv2.findHomography(pt9, ref_pt9, method=cv2.RANSAC)
    aligned = cv2.warpPerspective(image, homo, (WIDTH, HEIGHT))
    match = match.reshape(-1)
    return aligned, homo, match


def normalise_by_homography(image, keypoint):
    """Apply homography normalization to image"""
    pt9 = [[k[0], k[1]] for k in keypoint]
    normalised, homo, match = normalise_image(image, pt9)
    for i in range(len(keypoint)):
        keypoint[i].append(match[i])
    return normalised, keypoint, homo


def interpolate_mapping(gridpoint_xy):
    """Interpolate missing grid points"""
    mx, my = np.meshgrid(np.arange(0, 57), np.arange(0, 44))
    coord = np.stack([mx, my], axis=-1).reshape(-1, 2)
    value = gridpoint_xy.copy()
    value = value.reshape(-1, 2)
    missing = np.all(value == [0, 0], axis=1)
    interpolate_xy = griddata(coord[~missing], value[~missing], (mx, my), method='cubic')
    interpolate_xy[np.isnan(interpolate_xy)] = 0
    return interpolate_xy


def segment_to_endpoints_fitline(mask):
    """Fit line to segment and return endpoints"""
    ys, xs = np.nonzero(mask)
    if xs.size < 2:
        return None
    
    pts = np.column_stack([xs, ys]).astype(np.float32)
    
    if pts.shape[0] > 20000:
        idx = np.random.choice(pts.shape[0], 20000, replace=False)
        pts = pts[idx]
    
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    u = np.array([vx, vy], dtype=np.float32)
    u /= (np.linalg.norm(u) + 1e-12)
    p0 = np.array([x0, y0], dtype=np.float32)
    
    t = ((pts - p0) @ u)
    t_min, t_max = t.min(), t.max()
    pA = p0 + t_min * u
    pB = p0 + t_max * u
    
    return int(round(pA[0])), int(round(pA[1])), int(round(pB[0])), int(round(pB[1]))


def line_params(x1, y1, x2, y2):
    """Calculate line parameters"""
    theta = np.arctan2(y2 - y1, x2 - x1)
    nx, ny = -np.sin(theta), np.cos(theta)
    rho = x1 * nx + y1 * ny
    return theta, rho, (nx, ny)


def compare_segment(seg1, seg2):
    """Compare two segments for similarity"""
    x11, y11, x12, y12 = seg1
    x21, y21, x22, y22 = seg2
    
    theta1, ρ1, n1 = line_params(x11, y11, x12, y12)
    theta2, ρ2, n2 = line_params(x21, y21, x22, y22)
    
    dtheta = np.abs((theta1 - theta2 + np.pi / 2) % np.pi - np.pi / 2)
    dρ = abs(ρ1 - ρ2)
    
    dxy = np.min([
        np.abs(x11 - x21) + np.abs(y11 - y21),
        np.abs(x11 - x22) + np.abs(y11 - y22),
        np.abs(x12 - x21) + np.abs(y12 - y21),
        np.abs(x12 - x22) + np.abs(y12 - y22),
    ])
    
    dtheta = dtheta / np.pi * 180
    return dtheta, dρ, dxy


def canonical_y_order(x1, y1, x2, y2):
    """Ensure y-coordinates are in increasing order"""
    if y2 < y1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return x1, y1, x2, y2


def canonical_x_order(x1, y1, x2, y2):
    """Ensure x-coordinates are in increasing order"""
    if x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return x1, y1, x2, y2


def output_to_predict_stage1(image, output):
    """Process Stage 1 output to get grid mapping"""
    marker = output['marker'][0]
    gridpoint = output['gridpoint'][0, 0]
    gridhline = output['gridhline'][0]
    gridvline = output['gridvline'][0]
    
    marker = marker.argmax(0).byte().data.cpu().numpy()
    gridpoint = gridpoint.float().data.cpu().numpy()
    gridhline = gridhline.float().data.cpu().numpy()
    gridvline = gridvline.float().data.cpu().numpy()
    
    gridvline = gridvline.argmax(0).astype(np.uint8)
    gridhline = gridhline.argmax(0).astype(np.uint8)
    
    # Process points
    cc = cc3d.connected_components(gridpoint > 0.5)
    stats = cc3d.statistics(cc)
    point_yx = stats['centroids'][1:]
    point_yx = np.round(point_yx).astype(np.int32)
    
    # Process vertical lines
    gvfiltered = np.zeros_like(gridvline)
    cc = cc3d.connected_components(gridvline != 0)
    num_line = cc.max()
    for l in range(1, num_line + 1):
        t = (cc == l)
        bincount = np.bincount(gridvline[t])
        c = bincount.argmax()
        gvfiltered[t] = c
    
    # Filter vertical lines
    for l in range(1, num_line + 1):
        cc = cc3d.connected_components(gvfiltered == l)
        if cc.max() > 1:
            num = cc.max() + 1
            stats = cc3d.statistics(cc)
            area = stats['voxel_counts'][1:]
            label = np.arange(1, num)
            
            argsort = np.argsort(area)[::-1]
            area = area[argsort]
            label = label[argsort]
            
            if area[0] < 7:
                continue
            main_segment = segment_to_endpoints_fitline(cc == label[0])
            main_segment = canonical_y_order(*main_segment)
            
            for j in range(1, len(label)):
                if area[j] < 7:
                    continue
                segment = segment_to_endpoints_fitline(cc == label[j])
                segment = canonical_y_order(*segment)
                ang_dis, ori_dis, seg_dis = compare_segment(main_segment, segment)
                
                if ori_dis <= 5:
                    gvfiltered[cc == label[j]] = l
    
    vcc = gvfiltered.copy()
    
    # Process horizontal lines
    ghfiltered = np.zeros_like(gridhline)
    cc = cc3d.connected_components(gridhline != 0)
    num_line = cc.max()
    for l in range(1, num_line + 1):
        t = (cc == l)
        bincount = np.bincount(gridhline[t])
        c = bincount.argmax()
        ghfiltered[t] = c
    
    # Filter horizontal lines
    for l in range(1, num_line + 1):
        cc = cc3d.connected_components(ghfiltered == l)
        if cc.max() > 1:
            num = cc.max() + 1
            stats = cc3d.statistics(cc)
            area = stats['voxel_counts'][1:]
            label = np.arange(1, num)
            
            argsort = np.argsort(area)[::-1]
            area = area[argsort]
            label = label[argsort]
            
            if area[0] < 7:
                continue
            main_segment = segment_to_endpoints_fitline(cc == label[0])
            main_segment = canonical_x_order(*main_segment)
            
            for j in range(1, len(label)):
                if area[j] < 7:
                    continue
                segment = segment_to_endpoints_fitline(cc == label[j])
                segment = canonical_x_order(*segment)
                ang_dis, ori_dis, seg_dis = compare_segment(main_segment, segment)
                
                if ori_dis <= 5:
                    ghfiltered[cc == label[j]] = l
    
    hcc = ghfiltered.copy()
    
    # Create grid mapping
    gridpoint_xy = np.zeros((44, 57, 2), np.float32)
    for y, x in point_yx:
        uy = ROUND(y)
        ux = ROUND(x)
        j = hcc[uy, ux]
        i = vcc[uy, ux]
        if (j == 0) | (i == 0):
            continue
        gridpoint_xy[j - 1, i - 1] = [x, y]
    
    gridpoint_xy = interpolate_mapping(gridpoint_xy)
    return gridpoint_xy


def rectify_image(image, gridpoint_xy):
    """Rectify image using grid mapping"""
    H, W = 1700, 2200  # Reference size (output size)
    H1, W1 = image.shape[:2]
    sparse_map = gridpoint_xy / [[[W1 - 1, H1 - 1]]] * 2 - 1
    sparse_map = torch.from_numpy(np.ascontiguousarray(sparse_map.transpose(2, 0, 1))).unsqueeze(0).float()
    dense_map = F.interpolate(sparse_map, size=(H, W), mode='bilinear', align_corners=True)
    distort = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).float()
    rectified = F.grid_sample(
        distort, dense_map.permute(0, 2, 3, 1), mode='bilinear', padding_mode='border', align_corners=False
    )
    rectified = rectified.data.cpu().numpy()
    rectified = rectified[0].transpose(1, 2, 0).astype(np.uint8)
    return rectified


def process_image(image_path, save_path, stage0_weight, stage1_weight, debug=False):
    """
    Main processing function
    Args:
        image_path: Path to input ECG image
        save_path: Path to save rectified image
        stage0_weight: Path to stage0 model weights
        stage1_weight: Path to stage1 model weights
        debug: If True, save intermediate results
    """
    print(f"Processing: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Stage 0: Rotation and keypoint detection
    print("Stage 0: Keypoint detection and rotation...")
    net0 = load_net_stage0(stage0_weight)
    batch0 = image_to_batch_stage0(image)
    
    with torch.no_grad():
        output0 = net0(batch0)
    
    rotated, keypoint = output_to_predict_stage0(image, batch0, output0)
    normalised, keypoint, homo = normalise_by_homography(rotated, keypoint)
    
    if debug:
        debug_dir = os.path.join(os.path.dirname(save_path), 'debug')
        os.makedirs(debug_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        cv2.imwrite(os.path.join(debug_dir, f"{base_name}_stage0_normalized.png"), 
                    cv2.cvtColor(normalised, cv2.COLOR_RGB2BGR))
    
    # Stage 1: Grid detection and rectification
    print("Stage 1: Grid detection and rectification...")
    net1 = load_net_stage1(stage1_weight)
    
    # Prepare image for stage 1
    image1 = torch.from_numpy(np.ascontiguousarray(normalised.transpose(2, 0, 1))).unsqueeze(0).float()
    batch1 = {'image': image1}
    
    with torch.no_grad():
        output1 = net1(batch1)
    
    gridpoint_xy = output_to_predict_stage1(normalised, output1)
    rectified = rectify_image(normalised, gridpoint_xy)
    
    # Save rectified image
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR))
    print(f"Saved rectified image: {save_path}")
    
    # Apply contrast stretching and Sauvola binarization
    # Convert to grayscale for binarization
    rectified_gray = cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY)
    
    # Apply contrast stretching
    contrast_stretched = contrast_stretch_0_255(rectified_gray)
    
    # Apply Sauvola binarization
    # Using radius=15 (window size 31x31) with default k and r parameters
    sauvola_binary = sauvola_binarize(contrast_stretched, radius=15, k=0.0, r=0.0)
    
    # Crop to remove top 356 rows (header/metadata area) and keep only 2176 pixels width
    crop_top = 356
    crop_width = 2176
    sauvola_cropped = sauvola_binary[crop_top:, :crop_width]
    
    # Scale up: 3× vertically (better mV sensitivity), 2× horizontally
    # 1344×2176 -> 4032×4352
    sauvola_scaled = cv2.resize(sauvola_cropped, (crop_width * 2, (sauvola_cropped.shape[0]) * 3), 
                                interpolation=cv2.INTER_NEAREST)
    
    # Save Sauvola binarized, cropped and scaled version
    base_path = os.path.splitext(save_path)[0]
    sauvola_path = f"{base_path}_sauvola.png"
    cv2.imwrite(sauvola_path, sauvola_scaled)
    print(f"Saved Sauvola binarized image (cropped, scaled Y×3, X×2 -> {sauvola_scaled.shape[0]}×{sauvola_scaled.shape[1]}): {sauvola_path}")
    
    if debug:
        # Save gridpoint mapping
        np.save(os.path.join(debug_dir, f"{base_name}_gridpoint_xy.npy"), gridpoint_xy)
        # Save contrast stretched version for inspection
        contrast_path = os.path.join(debug_dir, f"{base_name}_contrast_stretched.png")
        cv2.imwrite(contrast_path, contrast_stretched)
        print(f"Saved debug info to: {debug_dir}")
    
    return rectified, gridpoint_xy


def main():
    parser = argparse.ArgumentParser(description='ECG Image Rectification')
    parser.add_argument('--image_path', type=str, required=True, help='Path to input ECG image')
    parser.add_argument('--save_path', type=str, required=True, help='Path to save rectified image')
    parser.add_argument('--stage0_weight', type=str, 
                        default='../hengck23-submit-physionet/weight/stage0-640x512-net-iter_0004200.pt',
                        help='Path to stage0 model weights')
    parser.add_argument('--stage1_weight', type=str,
                        default='../physio-seg-public-pytorch-net3_009_4200-v1/iter_0004200.pt',
                        help='Path to stage1 model weights')
    parser.add_argument('--debug', action='store_true', help='Save debug information')
    
    args = parser.parse_args()
    
    # Resolve relative paths
    if not os.path.isabs(args.stage0_weight):
        args.stage0_weight = os.path.join(os.path.dirname(__file__), args.stage0_weight)
    if not os.path.isabs(args.stage1_weight):
        args.stage1_weight = os.path.join(os.path.dirname(__file__), args.stage1_weight)
    
    process_image(args.image_path, args.save_path, args.stage0_weight, args.stage1_weight, args.debug)


if __name__ == '__main__':
    main()
