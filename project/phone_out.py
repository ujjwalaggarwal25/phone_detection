import cv2
import mediapipe as mp
import tkinter as tk
from ultralytics import YOLO
import threading
import time
import numpy as np
import pygame
import torch
import os
import sys

# GPU Check
use_gpu = torch.cuda.is_available()
device = 0 if use_gpu else 'cpu'
print(f"=== GPU Setup ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {use_gpu}")
if use_gpu:
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
print(f"Using device: {device}")
print("==================")

# MediaPipe Initialization (CPU-based for context)
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Load YOLOv8x Model (High accuracy, class 67 = 'cell phone')
model_path = 'yolov8x.pt'  # Change to 'yolov8m.pt' if too slow
model = YOLO(model_path)
model.to(device)
print(f"Model loaded on: {next(model.model.parameters()).device}")

# Detection Parameters
min_conf = 0.25  # Adaptive confidence threshold
min_area = 200   # Min bounding box area (pixels)
max_area = 10000 # Max area (ignores large objects)
aspect_min, aspect_max = 0.5, 2.0  # Phone-like aspect ratio
overlap_threshold = 0.3  # IoU threshold for hand/face overlap
no_detect_count = 0
max_no_detect = 10  # Frames before lowering confidence

# Performance Parameters
detect_every_n_frames = 2  # Run detection every N frames (1=full, higher=faster)
use_clahe = True  # Lighting enhancement (auto-disable if slow)
target_fps = 20
frame_skip_counter = 0
fps_times = []  # For FPS averaging

phone_detected = False
blackout_active = False  # Prevent multiple blackouts

def preprocess_frame(frame, use_clahe_local=True):
    """Preprocess frame for YOLO: Resize to 640x640 + optional CLAHE for lighting."""
    h, w = frame.shape[:2]
    frame_resized = cv2.resize(frame, (640, 640))
    if use_clahe_local:
        lab = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        frame_resized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return frame_resized, (h, w)

def calculate_iou(box1, box2):
    """Calculate Intersection over Union for overlap check."""
    x1, y1, x2, y2 = box1
    x1_, y1_, x2_, y2_ = box2
    xi1 = max(x1, x1_)
    yi1 = max(y1, y1_)
    xi2 = min(x2, x2_)
    yi2 = min(y2, y2_)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_ - x1_) * (y2_ - y1_)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def detect_phone_usage(frame):
    """Core detection: YOLO + MediaPipe overlap for phone usage verification."""
    global phone_detected, min_conf, no_detect_count, use_clahe
    phone_detected = False
    orig_h, orig_w = frame.shape[:2]
    
    # Preprocess for YOLO
    processed_frame, orig_shape = preprocess_frame(frame, use_clahe)
    
    # YOLO Inference (GPU/CPU)
    results = model(processed_frame, classes=67, conf=min_conf, verbose=False, device=device)
    
    # MediaPipe on downsampled frame for speed
    small_frame = cv2.resize(frame, (320, 240))
    small_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(small_rgb)
    face_results = face_detection.process(small_rgb)
    
    hand_boxes = []
    face_boxes = []
    
    # Extract hand landmarks (scale to original size)
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            min_x, min_y, max_x, max_y = 1.0, 1.0, 0.0, 0.0
            for lm in hand_landmarks.landmark:
                min_x = min(min_x, lm.x)
                min_y = min(min_y, lm.y)
                max_x = max(max_x, lm.x)
                max_y = max(max_y, lm.y)
            x1 = int(min_x * orig_w)
            y1 = int(min_y * orig_h)
            x2 = int(max_x * orig_w)
            y2 = int(max_y * orig_h)
            hand_boxes.append((x1, y1, x2, y2))
            # Draw on original frame
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # Extract face boxes (scale to original)
    if face_results.detections:
        for detection in face_results.detections:
            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * orig_w)
            y = int(bbox.ymin * orig_h)
            w = int(bbox.width * orig_w)
            h = int(bbox.height * orig_h)
            face_boxes.append((x, y, x + w, y + h))
            mp_draw.draw_detection(frame, detection)
    
    # Post-process YOLO boxes
    valid_phones = []
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = box.conf[0].cpu().numpy()[0]
                # Scale to original frame
                scale_x = orig_w / 640
                scale_y = orig_h / 640
                x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)
                
                # Apply filters
                area = (x2 - x1) * (y2 - y1)
                aspect = (x2 - x1) / max(1, (y2 - y1))
                if min_area <= area <= max_area and aspect_min <= aspect <= aspect_max:
                    phone_box = (x1, y1, x2, y2)
                    
                    # Check overlap with hand or face
                    overlaps = any(calculate_iou(phone_box, hbox) > overlap_threshold for hbox in hand_boxes + face_boxes)
                    if overlaps:
                        valid_phones.append((conf, phone_box))
                        # Draw detection
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f'Phone: {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Adaptive confidence adjustment
    if not valid_phones:
        no_detect_count += 1
        if no_detect_count > max_no_detect:
            min_conf = max(0.1, min_conf - 0.05)
            print(f"Adaptive: Lowered conf to {min_conf:.2f} (no detections)")
            no_detect_count = 0
    else:
        no_detect_count = 0
        min_conf = min(0.5, min_conf + 0.01)
        phone_detected = True
        max_conf = max(c for c, _ in valid_phones)
        print(f"Phone usage detected! Conf: {max_conf:.2f}, Overlaps: {len(hand_boxes + face_boxes)}")
        return True
    
    return False

def blackout_screen(root, duration=5):
    """Trigger full-screen blackout with audio beep."""
    global blackout_active
    if blackout_active:
        return
    blackout_active = True
    
    # Audio beep (pygame)
    try:
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        sample_rate = 22050
        freq = 800
        beep_duration = 0.5
        t = np.linspace(0, beep_duration, int(sample_rate * beep_duration), False)
        beep = np.sin(2 * np.pi * freq * t)
        beep_sound = (beep * 32767).astype(np.int16)
        sound = pygame.sndarray.make_sound(np.column_stack((beep_sound, beep_sound)))
        sound.play()
    except:
        print("Audio beep failed (pygame issue).")
    
    print("Blackout activated!")
    
    # Full-screen black
    root.attributes('-fullscreen', True)
    root.configure(bg='black')
    canvas = tk.Canvas(root, bg='black', highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    root.update()
    
    time.sleep(duration)
    
    # Reset
    root.configure(bg='white')
    canvas.destroy()
    label = tk.Label(root, text="Detection Reset - System Active", bg='white', font=('Arial', 14))
    label.pack(expand=True)
    root.attributes('-fullscreen', False)
    root.update()
    blackout_active = False
    print("Blackout reset.")

def find_best_camera():
    """Exhaustive scan for working camera index and backend."""
    print("\n=== Camera Scan ===")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"OS: {os.name} ({sys.platform})")
    
    indices = range(4)  # Common indices 0-3
    backends = [cv2.CAP_ANY]
    if os.name == 'nt':  # Windows
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif sys.platform == 'darwin':  # macOS
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    else:  # Linux
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    
    for index in indices:
        for backend in backends:
            print(f"Testing index {index}, backend {backend}...")
            cap = cv2.VideoCapture(index, backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"SUCCESS! Index: {index}, Backend: {backend}, Frame shape: {frame.shape}")
                    cap.release()
                    return index, backend
            cap.release()
    
    print("No camera found. Check permissions/drivers (see troubleshooting).")
    return None, None

def video_loop(root):
    """Main video capture and detection loop."""
    global frame_skip_counter, fps_times, use_clahe, detect_every_n_frames
    camera_index, backend = find_best_camera()
    
    if camera_index is None:
        print("Cannot proceed without camera. Fix hardware/permissions and rerun.")
        return
    
    cap = cv2.VideoCapture(camera_index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, target_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print(f"Failed to open camera after scan (index {camera_index}, backend {backend}).")
        return
    
    print(f"Camera opened successfully. Starting detection... (GPU: {use_gpu})")
    print(f"Initial conf: {min_conf}, Skip frames: {detect_every_n_frames}")
    
    frame_count = 0
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame read failed. Retrying...")
            continue
        
        frame_count += 1
        current_time = time.time()
        fps = 1 / (current_time - start_time) if frame_count > 1 else 0
        fps_times.append(fps)
        if len(fps_times) > 30:
            fps_times.pop(0)
        avg_fps = np.mean(fps_times) if fps_times else 0
        
        # Auto-optimization if low FPS
        if avg_fps < 10:
            use_clahe = False
            detect_every_n_frames = max(3, detect_every_n_frames + 1)
            print(f"Auto-optimize: CLAHE off, Skip={detect_every_n_frames} (Avg FPS: {avg_fps:.1f})")
        
        frame_skip_counter += 1
        do_detection = (frame_skip_counter % detect_every_n_frames) == 0
        
        if do_detection:
            if detect_phone_usage(frame):
                threading.Thread(target=blackout_screen, args=(root, 5), daemon=True).start()
        
        # Overlay FPS and status
        status_text = f'FPS: {avg_fps:.1f} | Conf: {min_conf:.2f} | GPU: {use_gpu}'
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow('Refined Phone Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        start_time = current_time
    
    print(f"Final Avg FPS: {avg_fps:.1f}")
    cap.release()
    cv2.destroyAllWindows()

# Tkinter Monitored Window
root = tk.Tk()
root.title("Refined Phone Detection Monitor")
root.geometry("800x600")
root.configure(bg='white')
info_label = tk.Label(root,
                      text=f"YOLOv8x Phone Usage Detector Active\n(GPU: {use_gpu}, Device: {device})\nHold phone near face/hand to test.\nBlacks out on confirmed detection. Press 'q' in video to quit.",
                      bg='white', font=('Arial', 12), justify=tk.CENTER)
info_label.pack(expand=True, pady=20)

# Start video thread
threading.Thread(target=video_loop, args=(root,), daemon=True).start()

root.mainloop()
