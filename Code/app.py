import streamlit as st
import numpy as np
from PIL import Image
from streamlit_webrtc import VideoTransformerBase, webrtc_streamer
from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO('best.pt')

# Classes
classnames = ['fire']

st.set_page_config(page_title="Fire Detection App", page_icon=":fire:")

class ObjectDetectionTransformer(VideoTransformerBase):
    def __init__(self):
        super().__init__()

    def transform(self, frame):
        image = frame.to_ndarray(format="bgr24")

        # Perform object detection on the frame
        result = model(image)

        # Process detection results
        for info in result:
            boxes = info.boxes
            for box in boxes:
                confidence = box.conf[0]
                Class = int(box.cls[0])
                if confidence > 0.2 and classnames[Class] == 'fire':
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    text = f'{classnames[Class]} {confidence:.2f}'
                    cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return image

def main():
    st.title('Nhận diện lửa')

    activities = ["Hình ảnh", "Camera"]
    choice = st.sidebar.selectbox("Chọn cách nhận diện", activities)

    if choice == "Hình ảnh":
        detect_in_image()
    elif choice == "Camera":
        detect_in_camera()

def detect_in_image():
    uploaded_file = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Convert the file to an opencv image.
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        # Perform object detection on the image
        result = model(image)

        # Process detection results
        for info in result:
            boxes = info.boxes
            for box in boxes:
                confidence = box.conf[0]
                Class = int(box.cls[0])
                if confidence > 0.2 and classnames[Class] == 'fire':
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    text = f'{classnames[Class]} {confidence:.2f}'
                    cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Convert image back to PIL format
        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        st.image(image_pil, caption='Ảnh đã được phân tích', use_column_width=True)

def detect_in_camera():
    webrtc_ctx = webrtc_streamer(key="example", video_transformer_factory=ObjectDetectionTransformer)

if __name__ == "__main__":
    main()
