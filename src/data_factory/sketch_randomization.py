"""
Module: src/data_factory/sketch_randomization.py
Part of S2L-RealTime Project (ECCV 2026)
FINAL VERSION (V3): Includes Closure Reinforcement + Interior Scribbles.
"""
import numpy as np
import cv2
import random

def add_interior_scribbles(mask, density_prob=0.3):
    """
    Simulates a user 'coloring in' the region.
    Generates random curves that exist ONLY inside the mask.
    """
    h, w = mask.shape
    scribble_layer = np.zeros((h, w), dtype=np.uint8)
    
    # 1. Generate random noise lines everywhere
    # We use random curves/lines to simulate messy shading
    num_scribbles = random.randint(5, 15)
    for _ in range(num_scribbles):
        pt1 = (random.randint(0, w), random.randint(0, h))
        pt2 = (random.randint(0, w), random.randint(0, h))
        # Use random thickness for the scribble
        thick = random.randint(1, 2)
        cv2.line(scribble_layer, pt1, pt2, 255, thick)
        
    # 2. Mask them so they ONLY appear inside the object
    # This simulates the user staying (mostly) inside the lines
    # We erode the mask slightly so scribbles don't touch the very edge perfectly
    kernel = np.ones((3,3), np.uint8)
    inner_mask = cv2.erode(mask, kernel, iterations=1)
    
    interior_scribbles = cv2.bitwise_and(scribble_layer, scribble_layer, mask=inner_mask)
    
    return interior_scribbles

def mask_to_messy_sketch(mask):
    """
    Converts a binary mask (GT) into a messy, broken user sketch.
    Now supports 3 Modes: Clean Outline, Broken Outline, and Scribble Fill.
    """
    # Ensure mask is 0-255 uint8
    mask_uint8 = (mask * 255).astype(np.uint8)
    
    # 1. Extract Outline (The Container)
    edges = cv2.Canny(mask_uint8, 50, 150)
    edges = (edges > 0).astype(np.uint8)
    
    # 2. DECISION: Select Sketch Style
    # We mix styles to force the model to learn multiple ways to indicate a region.
    rand_val = random.random()
    
    sketch = edges.copy()
    
    if rand_val < 0.3:
        # --- TYPE A: CLEAN LOOP (30%) ---
        # Just the outline, mostly intact. Teaches "Topology/Closure".
        dropout = random.uniform(0.0, 0.05)
        # Reinforce closure
        kernel = np.ones((3, 3), np.uint8)
        sketch = cv2.morphologyEx(sketch, cv2.MORPH_CLOSE, kernel)

    elif rand_val < 0.7:
        # --- TYPE B: BROKEN SKETCH (40%) ---
        # High dropout. Teaches "Robustness" (connecting the dots).
        dropout = random.uniform(0.2, 0.5)

    else:
        # --- TYPE C: SCRIBBLE FILL (30%) ---
        # Outline + Interior Scribbles. Teaches "Fill Intent".
        dropout = random.uniform(0.1, 0.3)
        scribbles = add_interior_scribbles(mask_uint8)
        # Combine outline and scribbles
        sketch = cv2.bitwise_or(sketch, (scribbles > 0).astype(np.uint8))

    # Apply Dropout (Noise)
    if dropout > 0:
        noise_mask = np.random.rand(*sketch.shape) > dropout
        sketch = sketch * noise_mask.astype(np.uint8)
    
    # 3. Stroke Thickness Jitter (Simulate pressure)
    # Randomly make lines thicker
    k = random.randint(1, 3)
    kernel = np.ones((k, k), np.uint8)
    sketch = cv2.dilate(sketch, kernel, iterations=1)
    
    # 4. Binary 0/1 Output
    sketch = (sketch > 0).astype(np.uint8)

    return sketch