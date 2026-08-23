import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

file_path ="MAGFiLO_1.0_Kaggle_2026\\train\\MAGFiLO_1.0_Annotations_kaggle2026_train.json"
with open(file_path, 'r') as f:
    data = json.load(f)

print(data.keys())
print()
print(data["annotations"][1])
print()
print(data["categories"])
print()
print(data["images"][1])
print()
print(data["info"])