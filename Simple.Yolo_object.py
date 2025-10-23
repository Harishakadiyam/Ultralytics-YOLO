# pip install Ultralytics

import ultralytics
ultralytics.checks()

from ultralytics import YOLO
import numpy as np


model = YOLO("yolo11n.pt", task="detect") # Load a pretrained YOLOv8n model

detection_output = model.predict(source=r"C:\Users\Admin\Downloads\family1.jpg", conf= 0.25, save=True) 

print(detection_output)  # Print the detection outputs