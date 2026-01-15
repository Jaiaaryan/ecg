import cv2
import numpy as np

mask = cv2.imread('dataset/masks/1006427285-0001.png', 0)
print(f'Original: {mask.shape}')
print(f'Original row pixels: R1={np.sum(mask==64)}, R2={np.sum(mask==128)}, R3={np.sum(mask==192)}, R4={np.sum(mask==255)}')
print()

sizes = [
    (512, 832, 'Current'),
    (672, 1088, '3x reduction'),  
    (896, 1450, '2.25x reduction'),
    (1008, 1088, '4x reduction'),
    (1344, 2176, '2x reduction')
]

for h, w, name in sizes:
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    r1, r2, r3, r4 = np.sum(m==64), np.sum(m==128), np.sum(m==192), np.sum(m==255)
    total = r1+r2+r3+r4
    print(f'{name:20s} {h}x{w:4d}: R1={r1:5d}, R2={r2:5d}, R3={r3:5d}, R4={r4:5d}, Total={total:6d}')
