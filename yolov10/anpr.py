import streamlit as st
import os
import cv2
import numpy as np
from PIL import Image
import sqlite3
import json
from datetime import datetime
from ultralytics import YOLOv10
from paddleocr import PaddleOCR  # Changed from EasyOCR to PaddleOCR
import re
import pandas as pd
import tempfile

# Initialize the YOLOv10 Model
model = YOLOv10("yolov10/weights/best.pt")

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')  # Initialize PaddleOCR for English text

# Class Names
className = ["License"]

# Ensure the required directories exist
os.makedirs("json", exist_ok=True)
os.makedirs("resources", exist_ok=True)


# Helper Functions
def normalize_license_plate(plate):
    """
    Normalize the license plate by removing extra spaces and converting to uppercase.
    """
    return plate.strip().upper()


def paddle_ocr(frame, x1, y1, x2, y2):
    """
    Perform OCR on the cropped license plate region using PaddleOCR.
    """
    cropped_frame = frame[y1:y2, x1:x2]
    
    # Convert to RGB if needed (PaddleOCR expects RGB images)
    if len(cropped_frame.shape) == 2:  # Grayscale image
        cropped_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_GRAY2RGB)
    elif cropped_frame.shape[2] == 4:  # RGBA image
        cropped_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_RGBA2RGB)
    
    # Perform OCR
    result = ocr.ocr(cropped_frame, cls=True)
    
    text = ""
    if result and result[0]:  # Check if any text was detected
        # Get the text with the highest confidence score
        max_conf = 0
        for line in result[0]:
            detected_text = line[1][0]
            confidence = line[1][1]
            if confidence > max_conf and confidence > 0.6:  # Filter based on confidence threshold
                text = detected_text
                max_conf = confidence

    # Clean up the detected text
    pattern = re.compile('[\W]')
    text = pattern.sub('', text)
    text = text.replace("???", "")
    text = text.replace("O", "0")
    text = text.replace("粤", "")
    return normalize_license_plate(text)  # Normalize the license plate


def save_json(license_plates, startTime, endTime):
    """
    Save detected license plates to a JSON file.
    """
    interval_data = {
        "Start Time": startTime.isoformat(),
        "End Time": endTime.isoformat(),
        "License Plate": list(license_plates)
    }
    interval_file_path = f"json/output_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    with open(interval_file_path, 'w') as f:
        json.dump(interval_data, f, indent=2)

    # Append to cumulative JSON file
    cumulative_file_path = "json/LicensePlateData.json"
    if os.path.exists(cumulative_file_path):
        with open(cumulative_file_path, 'r') as f:
            existing_data = json.load(f)
    else:
        existing_data = []

    existing_data.append(interval_data)
    with open(cumulative_file_path, 'w') as f:
        json.dump(existing_data, f, indent=2)

    # Save to database
    save_to_database(license_plates, startTime, endTime)


def save_to_database(license_plates, start_time, end_time):
    """
    Save detected license plates to the SQLite database.
    """
    conn = sqlite3.connect('licensePlatesDatabase.db')
    cursor = conn.cursor()

    # Drop the existing table (if it exists) and recreate it with a UNIQUE constraint
    cursor.execute('DROP TABLE IF EXISTS LicensePlates')
    cursor.execute('''
        CREATE TABLE LicensePlates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TEXT,
            end_time TEXT,
            license_plate TEXT UNIQUE  -- Add UNIQUE constraint to prevent duplicates
        )
    ''')

    # Insert license plates into the database
    for plate in license_plates:
        try:
            cursor.execute('''
                INSERT INTO LicensePlates(start_time, end_time, license_plate)
                VALUES (?, ?, ?)
            ''', (start_time.isoformat(), end_time.isoformat(), plate))
        except sqlite3.IntegrityError:
            # Skip duplicate license plates
            st.warning(f"Duplicate license plate skipped: {plate}")

    conn.commit()
    conn.close()


def process_image(image):
    """
    Process an image to detect license plates.
    """
    frame = np.array(image)
    if len(frame.shape) == 2:  # Grayscale image
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    elif frame.shape[2] == 4:  # RGBA image
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)

    # Perform license plate detection
    results = model.predict(frame, conf=0.45)
    detected_plates = set()  # Store unique license plates

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red bounding box
            label = paddle_ocr(frame, x1, y1, x2, y2)  # Use PaddleOCR for text recognition
            if label:
                detected_plates.add(label)  # Add to set to ensure uniqueness
            textSize = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            c2 = x1 + textSize[0], y1 - textSize[1] - 3
            cv2.rectangle(frame, (x1, y1), c2, (0, 0, 255), -1)  # Red background for label
            cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), thickness=1,
                        lineType=cv2.LINE_AA)
            st.success(f"Detected License Plate: **{label}**")

    # Save detected plates to database
    if detected_plates:
        save_json(detected_plates, datetime.now(), datetime.now())

    return frame


def process_video(uploaded_file):
    """
    Process a video to detect license plates.
    """
    # Save the uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_file.read())
        video_path = tmp_file.name

    cap = cv2.VideoCapture(video_path)
    startTime = datetime.now()
    license_plates = set()  # Store unique license plates

    stframe = st.empty()  # Placeholder for the video frame
    progress_bar = st.progress(0)  # Progress bar for video processing

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Perform license plate detection
        results = model.predict(frame, conf=0.45)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red bounding box
                label = paddle_ocr(frame, x1, y1, x2, y2)  # Use PaddleOCR for text recognition
                if label:
                    license_plates.add(label)  # Add to set to ensure uniqueness
                textSize = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                c2 = x1 + textSize[0], y1 - textSize[1] - 3
                cv2.rectangle(frame, (x1, y1), c2, (0, 0, 255), -1)  # Red background for label
                cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), thickness=1,
                            lineType=cv2.LINE_AA)
                st.success(f"Detected License Plate: **{label}**")

        # Display the processed frame
        stframe.image(frame, channels="BGR", use_container_width=True)

        # Update progress bar
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        progress_bar.progress(current_frame / total_frames)

    # Save results after processing the entire video
    if license_plates:
        save_json(license_plates, startTime, datetime.now())

    cap.release()
    os.unlink(video_path)  # Delete the temporary file
    st.success("Video processing completed!")


def process_webcam():
    """
    Process live webcam feed to detect license plates.
    """
    cap = cv2.VideoCapture(0)
    startTime = datetime.now()
    license_plates = set()  # Store unique license plates

    stframe = st.empty()  # Placeholder for the webcam frame

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Perform license plate detection
        results = model.predict(frame, conf=0.45)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red bounding box
                label = paddle_ocr(frame, x1, y1, x2, y2)  # Use PaddleOCR for text recognition
                if label:
                    license_plates.add(label)  # Add to set to ensure uniqueness
                textSize = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                c2 = x1 + textSize[0], y1 - textSize[1] - 3
                cv2.rectangle(frame, (x1, y1), c2, (0, 0, 255), -1)  # Red background for label
                cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), thickness=1,
                            lineType=cv2.LINE_AA)
                st.success(f"Detected License Plate: **{label}**")

        # Display the processed frame
        stframe.image(frame, channels="BGR", use_container_width=True)

    # Save results after stopping the webcam
    if license_plates:
        save_json(license_plates, startTime, datetime.now())

    cap.release()


def show_database():
    """
    Display the database in a tabular format.
    """
    st.title("Database Records")
    conn = sqlite3.connect('licensePlatesDatabase.db')
    query = "SELECT * FROM LicensePlates"
    df = pd.read_sql_query(query, conn)
    conn.close()

    if not df.empty:
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("No records found in the database.")


# Streamlit App
def main():
    # Custom CSS for modern design
    st.markdown(
        """
        <style>
        /* Main background */
        .stApp {
            background-color: #f5f5f5;
            color: #333333;
        }
        /* Sidebar */
        .css-1d391kg {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }
        /* Navigation bar title */
        .sidebar .sidebar-content {
            background-color: #ffffff;
        }
        /* Heading */
        h1 {
            color: #333333;
            font-size: 36px;
            font-weight: bold;
            text-align: center;
            margin-bottom: 20px;
        }
        /* Buttons */
        .stButton>button {
            background-color: #ff4b4b;
            color: white;
            border-radius: 5px;
            padding: 10px 20px;
            font-size: 16px;
            font-weight: bold;
            transition: background-color 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #ff1c1c;
        }
        /* File uploader */
        .stFileUploader>div>div {
            background-color: #ffffff;
            border-radius: 5px;
            padding: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }
        /* Success messages */
        .stSuccess {
            background-color: #4CAF50;
            color: white;
            border-radius: 5px;
            padding: 10px;
            font-size: 16px;
            font-weight: bold;
        }
        /* Database table */
        .stDataFrame {
            background-color: #ffffff;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }
        /* Progress bar */
        .stProgress>div>div>div {
            background-color: #ff4b4b;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Stylish heading
    st.markdown("<h1>Automatic Number Plate Detection</h1>", unsafe_allow_html=True)

    # Sidebar Navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.radio(
        "Choose the app mode",
        ["Upload Video", "Upload Image", "Webcam", "Show Database", "Clear Database"],
        index=0,
    )

    if app_mode == "Upload Video":
        st.title("Upload Video")
        uploaded_file = st.file_uploader("Choose a video file", type=["mp4"])
        if uploaded_file is not None:
            process_video(uploaded_file)

    elif app_mode == "Upload Image":
        st.title("Upload Image")
        uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            processed_image = process_image(image)
            st.image(processed_image, caption="Processed Image", use_container_width=True)

    elif app_mode == "Webcam":
        st.title("Webcam")
        if st.button("Start Webcam"):
            process_webcam()

    elif app_mode == "Show Database":
        show_database()

    elif app_mode == "Clear Database":
        st.title("Clear Database")
        if st.button("Clear Database"):
            conn = sqlite3.connect('licensePlatesDatabase.db')
            cursor = conn.cursor()
            cursor.execute('DELETE FROM LicensePlates')
            conn.commit()
            conn.close()
            st.success("Database cleared successfully!")


if __name__ == "__main__":
    main()