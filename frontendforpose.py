import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import os

# Title of the app
st.title("YOLO Pose Estimator App")

# Upload video file
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # Load YOLOv8 pose model
    model = YOLO('yolov8n-pose.pt')

    # Create a placeholder for video display
    stframe = st.empty()

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Create a temporary file to save the annotated video
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    st.text("Processing video... This may take a while ⏳")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO inference
        results = model(frame)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Write annotated frame to output video
        out.write(annotated_frame)

        # Optional: show live frame in Streamlit (slower)
        stframe.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
    out.release()

    st.text("Video processing complete! ✅")

    # Display download button
    st.video(output_path)
    st.download_button(
        label="Download Annotated Video",
        data=open(output_path, "rb"),
        file_name="annotated_video.mp4",
        mime="video/mp4"
    )