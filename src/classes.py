"""Class list, colors and the LoveDA -> our-classes mapping."""
import numpy as np

CLASS_NAMES = ["Other", "Building", "Road", "Forest", "Grass", "Vacant", "Water"]
CLASS_COLORS = ["#d9d9d9", "#e75480", "#1f2a5a", "#1b7837", "#8fd16a", "#e8d3a6", "#4a90d9"]
NUM_CLASSES = len(CLASS_NAMES)

UNKNOWN = 254   # not labeled yet (to be pseudo-labeled)
IGNORE = 255    # never used in the loss

#                     LoveDA: 0    1  2  3  4  5  6  7
#              (no-data, background, building, road, water, barren, forest, agriculture)
LOVEDA_TO_OURS = np.array([IGNORE, 0, 1, 2, 6, 5, 3, 4], dtype=np.uint8)

# Pixel share (%) per class in LoveDA train (urban + rural), measured in Round 2.
# Used for the class weights in the loss.
LOVEDA_SHARE = [36.7, 10.7, 5.3, 16.0, 19.9, 6.0, 5.5]


def convert_loveda_mask(mask):
    return LOVEDA_TO_OURS[mask]
