import streamlit as st
import cv2
import random
import tempfile
from ultralytics import YOLO
import numpy as np

# Title
st.title("YOLO Object Detection Video App")

# Upload video
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # Load YOLOv8 model
    model = YOLO("weights/yolov8n.pt")  # update path if needed

    # Load class list
    with open("utils/coco.txt", "r") as f:
        class_list = f.read().splitlines()

    # Generate random colors for each class
    detection_colors = [
        (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        for _ in class_list
    ]

    stframe = st.empty()
    cap = cv2.VideoCapture(video_path)

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Output video temporary file
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    st.text("Processing video... This may take a while ⏳")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO prediction
        results = model.predict(source=[frame], conf=0.45)

        # Draw bounding boxes
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                clsID = int(box.cls.numpy()[0])
                conf = round(float(box.conf.numpy()[0]), 3)
                bb = box.xyxy.numpy()[0].astype(int)

                color = detection_colors[clsID]
                cv2.rectangle(frame, (bb[0], bb[1]), (bb[2], bb[3]), color, 3)
                cv2.putText(
                    frame,
                    f"{class_list[clsID]} {conf}",
                    (bb[0], bb[1] - 10),
                    cv2.FONT_HERSHEY_COMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )

        # Write frame to output video
        out.write(frame)

        # Display live frame in Streamlit
        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
    out.release()

    st.text("Video processing complete! ✅")

    # Display output video
    st.video(output_path)
    st.download_button(
        label="Download Annotated Video",
        data=open(output_path, "rb"),
        file_name="annotated_video.mp4",
        mime="video/mp4",
    )