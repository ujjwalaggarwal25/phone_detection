# phone_blackout_robust.py
import time
import platform
import numpy as np
import cv2
import torch
from ultralytics import YOLO

# -------------------------
# AUTO MODEL SELECTION
# -------------------------
# If you have CUDA available, use a larger model for higher accuracy.
# On CPU we pick a faster/smaller model to avoid huge slowdowns.
if torch.cuda.is_available():
    MODEL_NAME = "yolov8x.pt"   # higher accuracy (bigger download + slower)
    IMG_MAX_DIM = 1280
    CONF_THRESHOLD = 0.55
else:
    MODEL_NAME = "yolov8s.pt"   # good compromise for CPU
    IMG_MAX_DIM = 640
    CONF_THRESHOLD = 0.65

print(f"Using model: {MODEL_NAME}  img_max_dim={IMG_MAX_DIM}  conf_threshold={CONF_THRESHOLD}")

# Load model (it will download automatically if needed)
model = YOLO(MODEL_NAME)

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows: use CAP_DSHOW
if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Close any other app using the camera and try again.")

cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Camera Feed", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# -------------------------
# DETECTION + TRACKING HYPERPARAMS
# -------------------------
PHONE_CLASS_ID = 67  # COCO cell phone
REQUIRED_CONSECUTIVE_HITS = 3   # confirm after this many matching frames
ALLOWED_CONSECUTIVE_MISSES = 3  # tolerate these many misses before resetting
IOU_TRACKING_THRESHOLD = 0.35  # overlap required to consider same object
MIN_BOX_WIDTH_PX = 40          # absolute min width in pixels (on processed frame)
MIN_BOX_HEIGHT_PX = 60
MIN_AREA_FRAC = 0.002          # box area >= fraction of processing frame
ASPECT_RATIO_MIN = 1.1         # height/width
ASPECT_RATIO_MAX = 3.5
BOTTOM_IGNORE_RATIO = 0.90     # ignore detections whose bottom is below this fraction (likely on-desk)

# sound setup
IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

# tracking state
tracked_box = None     # last tracked bbox in processing-frame coords [x1,y1,x2,y2]
consec_hits = 0
consec_misses = 0
phone_on = False
last_transition_time = 0.0

def iou(boxA, boxB):
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])
    interW = max(0, x2 - x1)
    interH = max(0, y2 - y1)
    interArea = interW * interH
    areaA = max(0, (boxA[2]-boxA[0]) * (boxA[3]-boxA[1]))
    areaB = max(0, (boxB[2]-boxB[0]) * (boxB[3]-boxB[1]))
    union = areaA + areaB - interArea
    return interArea / union if union > 0 else 0.0

def beep_once():
    if IS_WINDOWS:
        import winsound
        winsound.Beep(1000, 300)
    elif IS_LINUX:
        import os
        os.system('play -nq -t alsa synth 0.25 sine 1000 2>/dev/null')
    else:
        # macOS or unknown - skip sound to avoid dependency issues
        pass

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame not received — exiting")
            break

        h_orig, w_orig = frame.shape[:2]

        # Resize processing frame to keep the longest side = IMG_MAX_DIM (maintain aspect)
        scale = 1.0
        if max(h_orig, w_orig) > IMG_MAX_DIM:
            scale = IMG_MAX_DIM / float(max(h_orig, w_orig))
            proc = cv2.resize(frame, (int(w_orig*scale), int(h_orig*scale)))
        else:
            proc = frame.copy()

        ph, pw = proc.shape[:2]

        # run detection on proc frame
        # pass imgsz to encourage the model to use higher resolution if available
        results = model(proc, imgsz=IMG_MAX_DIM, conf=CONF_THRESHOLD, iou=0.45, verbose=False)

        # Extract boxes / class / conf as numpy arrays (handle empty results)
        bboxes = []
        if len(results) > 0 and hasattr(results[0], "boxes"):
            if len(results[0].boxes) > 0:
                boxes_np = results[0].boxes.xyxy.cpu().numpy()
                classes_np = results[0].boxes.cls.cpu().numpy()
                confs_np = results[0].boxes.conf.cpu().numpy()
                for box, cls, conf in zip(boxes_np, classes_np, confs_np):
                    if int(cls) == PHONE_CLASS_ID and conf >= CONF_THRESHOLD:
                        x1, y1, x2, y2 = box.astype(int)
                        w_box = x2 - x1
                        h_box = y2 - y1
                        area_frac = (w_box * h_box) / float(pw * ph)
                        aspect_ratio = (h_box / float(w_box + 1e-6))
                        bottom_ratio = y2 / float(ph)
                        # apply geometric filters to reduce false positives
                        if w_box < MIN_BOX_WIDTH_PX or h_box < MIN_BOX_HEIGHT_PX:
                            continue
                        if area_frac < MIN_AREA_FRAC:
                            continue
                        if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
                            continue
                        if bottom_ratio > BOTTOM_IGNORE_RATIO:
                            # likely lying on desk -> ignore (change this if you want desk detection)
                            continue
                        bboxes.append((np.array([x1,y1,x2,y2]), float(conf)))

        # --------- tracking logic ----------
        candidate = None
        if len(bboxes) > 0:
            # pick best candidate (highest confidence) among filtered boxes
            bboxes.sort(key=lambda x: x[1], reverse=True)
            candidate = bboxes[0][0]  # numpy array [x1,y1,x2,y2]

        if tracked_box is None:
            if candidate is not None:
                tracked_box = candidate.copy()
                consec_hits = 1
                consec_misses = 0
            else:
                # nothing found
                consec_hits = 0
                consec_misses = min(consec_misses+1, ALLOWED_CONSECUTIVE_MISSES+1)
        else:
            if candidate is not None:
                overlap = iou(tracked_box, candidate)
                if overlap >= IOU_TRACKING_THRESHOLD:
                    # continue tracking: update tracked_box (smooth with simple average)
                    tracked_box = ((tracked_box.astype(float) * 0.6) + (candidate.astype(float) * 0.4)).astype(int)
                    consec_hits += 1
                    consec_misses = 0
                else:
                    # candidate exists but doesn't match tracked object -> either a new object or false positive
                    # we will treat as potential new track: choose higher-confidence rule: if candidate conf was much higher,
                    # start tracking it, else increment miss.
                    # For simplicity, treat as miss here
                    consec_misses += 1
            else:
                # nothing detected this frame
                consec_misses += 1

            # reset if too many misses
            if consec_misses > ALLOWED_CONSECUTIVE_MISSES:
                tracked_box = None
                consec_hits = 0
                consec_misses = 0

        # Decide phone_on after N hits
        was_phone_on = phone_on
        if consec_hits >= REQUIRED_CONSECUTIVE_HITS:
            phone_on = True
        else:
            # if we have misses recently and not enough hits, consider it off
            if consec_misses > ALLOWED_CONSECUTIVE_MISSES:
                phone_on = False

        # play beep on transition off->on
        if phone_on and not was_phone_on:
            beep_once()
            last_transition_time = time.time()

        # ---------- display ----------
        if phone_on:
            blackout = np.zeros_like(frame)
            cv2.putText(blackout, "PHONE DETECTED!", (50, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,255), 5, cv2.LINE_AA)
            cv2.imshow("Camera Feed", blackout)
        else:
            # show live frame with optional debug overlay (comment out debug if not needed)
            debug = frame.copy()
            # draw tracked box (scaled back if proc was resized)
            if tracked_box is not None:
                # tracked_box is in proc coords -> scale back to original frame coordinates
                scale_back = 1.0/scale
                x1,y1,x2,y2 = (tracked_box * scale_back).astype(int)
                cv2.rectangle(debug, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(debug, "candidate", (x1, max(20,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
            cv2.imshow("Camera Feed", debug)

        # exit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
