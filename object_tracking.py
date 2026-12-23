import cv2
import time
from ultralytics import YOLO

# Load fast, reliable YOLOv8 model (already downloaded on your laptop)
model = YOLO("yolov8s.pt")

# Try default camera backend first, fallback to DirectShow if needed
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Set standard resolution and give camera a moment to warm up
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
time.sleep(0.5)

print("Camera started! Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    # Mirror the video so left stays left and right stays right
    frame = cv2.flip(frame, 1)

    # Detect and track objects (conf=0.25 catches more objects)
    results = model.track(frame, persist=True, conf=0.45, verbose=False)

    # Draw bounding boxes with object names, tracking IDs, and confidence
    annotated_frame = results[0].plot(labels=True, boxes=True, conf=True)

    cv2.imshow("Object Detection & Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()