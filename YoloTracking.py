import cv2
from ultralytics import YOLO

# Load the YOLOv8 Model for tracking
model = YOLO('yolov8n.pt')

cap= cv2.VideoCapture(r"C:\Users\Admin\Downloads\kids.mp4")

if not cap.isOpened():
  print("Error: Could not open video.")
exit()
      
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Perform tracking inference on the frame
    results = model(frame)

    # Annotate the frame with tracking results
    annotated_frame = results[0].plot()

    # Display the annotated frame
    cv2.imshow('YOLOv8 Tracking', annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break