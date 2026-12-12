import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="Indian Traffic Analysis",
    page_icon="🚦",
    layout="wide"
)

st.title("Indian Traffic Violation Analysis System")
st.write("AI-powered vehicle, rider and helmet detection")

# Load models

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():

    rider_model = YOLO(
        str(BASE_DIR / "models" / "rider_safety.pt")
    )

    vehicle_model = YOLO(
        str(BASE_DIR / "models" / "vehicle_detector.pt")
    )

    person_model = YOLO(
        str(BASE_DIR / "models" / "person_detector.pt")
    )

    return rider_model, vehicle_model, person_model

rider_model, vehicle_model, person_model = load_models()

# Image upload
uploaded_file = st.file_uploader(
    "Upload a traffic image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    file_bytes = uploaded_file.getvalue()

    image = cv2.imdecode(
        __import__("numpy").frombuffer(file_bytes, __import__("numpy").uint8),
        cv2.IMREAD_COLOR
    )

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
        temp.write(file_bytes)
        image_path = temp.name

    # Run models
    with st.spinner("Analysing traffic image..."):

        rider_result = rider_model.predict(
            image_path, imgsz=640, conf=0.25,
            device=0, verbose=False
        )[0]

        vehicle_result = vehicle_model.predict(
            image_path, imgsz=640, conf=0.25,
            device=0, verbose=False
        )[0]

        person_result = person_model.predict(
            image_path, imgsz=640, conf=0.25,
            classes=[0], device=0, verbose=False
        )[0]

    os.remove(image_path)

    # Count detections
    riders = sum(
        1 for b in rider_result.boxes
        if rider_model.names[int(b.cls[0])] == "Rider"
    )

    helmets = sum(
        1 for b in rider_result.boxes
        if rider_model.names[int(b.cls[0])] == "Helmet"
    )

    non_helmets = sum(
        1 for b in rider_result.boxes
        if rider_model.names[int(b.cls[0])] == "Non-helmet"
    )

    motorcycles = sum(
        1 for b in vehicle_result.boxes
        if vehicle_model.names[int(b.cls[0])] == "Motorcycle"
    )

    cars = sum(
        1 for b in vehicle_result.boxes
        if vehicle_model.names[int(b.cls[0])] == "Car"
    )

    people = len(person_result.boxes)

    # Draw detections
    for result, model, color in [
        (rider_result, rider_model, (0, 255, 0)),
        (vehicle_result, vehicle_model, (0, 0, 255)),
        (person_result, person_model, (255, 0, 0))
    ]:

        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if model == person_model:
                label = "Person"
            else:
                label = model.names[int(box.cls[0])]

            cv2.rectangle(
                image, (x1, y1), (x2, y2), color, 2
            )

            cv2.putText(
                image, label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

    # Display results
    st.subheader("Detection Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Riders", riders)
    col1.metric("People", people)

    col2.metric("Motorcycles", motorcycles)
    col2.metric("Cars", cars)

    col3.metric("Helmets", helmets)
    col3.metric("Non-helmets", non_helmets)

    st.subheader("Annotated Image")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    st.image(image_rgb, use_container_width=True)

    st.info(
        "Helmet and rider counts are model detections, "
        "not confirmed legal violations. OCR and reliable "
        "triple-riding classification are not implemented."
    )