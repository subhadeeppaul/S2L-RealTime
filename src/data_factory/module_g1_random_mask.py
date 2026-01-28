import numpy as np
import cv2
import random

def generate_random_mask(h, w):
    """
    Generates a random binary mask with strokes and blobs.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # 1. Random Lines/Strokes
    num_strokes = random.randint(3, 8)
    for _ in range(num_strokes):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        thickness = random.randint(10, 30)
        cv2.line(mask, (x1, y1), (x2, y2), 1, thickness)
        
    # 2. Random Blobs (Simulate closed shapes)
    num_blobs = random.randint(1, 3)
    for _ in range(num_blobs):
        center = (random.randint(0, w), random.randint(0, h))
        axes = (random.randint(20, 100), random.randint(20, 100))
        angle = random.randint(0, 360)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1) # -1 = filled

    return mask