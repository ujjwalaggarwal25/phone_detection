import cv2
import numpy as np
from ultralytics import YOLO

# Load stronger YOLO model (better accuracy)
model = YOLO("yolov8m.pt")   # change to yolov8x.pt if you have GPU

# Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows fix

CONFIDENCE_THRESHOLD = 0.7
PHONE_CLASS_ID = 67   # "cell phone" in COCO dataset
REQUIRED_CONSECUTIVE_HITS = 3

consecutive_hits = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for speed (still keeps accuracy reasonable)
    frame_resized = cv2.resize(frame, (640, 480))

    # Detect faces
    gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 6)

    # YOLO detection
    results = model(frame_resized, conf=CONFIDENCE_THRESHOLD, verbose=False)

    phone_detected = False
    for box, cls, conf in zip(results[0].boxes.xyxy, results[0].boxes.cls, results[0].boxes.conf):
        if int(cls) == PHONE_CLASS_ID and conf > CONFIDENCE_THRESHOLD:
            x1, y1, x2, y2 = box.cpu().numpy().astype(int)
            phone_center = ((x1 + x2) // 2, (y1 + y2) // 2)

            # Check if phone overlaps with a face region
            for (fx, fy, fw, fh) in faces:
                if fx <= phone_center[0] <= fx + fw and fy <= phone_center[1] <= fy + fh:
                    phone_detected = True
                    break

    # Temporal filter
    if phone_detected:
        consecutive_hits += 1
    else:
        consecutive_hits = 0

    if consecutive_hits >= REQUIRED_CONSECUTIVE_HITS:
        blackout = np.zeros_like(frame_resized)
        cv2.putText(blackout, "PHONE DETECTED!", (50, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        cv2.imshow("Camera Feed", blackout)
    else:
        cv2.imshow("Camera Feed", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# i need to use only the pretrained model from hugging faces to detect only the mobile not any ither object