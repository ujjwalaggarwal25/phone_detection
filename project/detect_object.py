from ultralytics import YOLO

# Load pre-trained YOLOv8 model
model = YOLO("yolov8n.pt")  # small model, fast inference

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)  # detect objects
    detections = results[0].boxes  # bounding boxes

    phone_detected = False
    for box, cls in zip(detections.xyxy, detections.cls):
        if int(cls) == 67:  # class ID for "cell phone" in COCO dataset
            phone_detected = True
            break

    if phone_detected:
        blackout = cv2.zeros_like(frame)
        cv2.imshow("Camera Feed", blackout)
    else:
        cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
