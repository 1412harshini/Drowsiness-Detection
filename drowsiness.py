from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
from collections import deque
import argparse
import numpy as np
import cv2
import dlib
import pygame
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import csv
import pickle
import time
from datetime import datetime
import sys


def preprocess_frame(frame, ir_mode=False):
    if frame is None:
        return None

    if frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    gray = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    if ir_mode and gray.ndim == 2:
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

    return gray


def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[13], mouth[19])
    B = dist.euclidean(mouth[14], mouth[18])
    C = dist.euclidean(mouth[15], mouth[17])
    D = dist.euclidean(mouth[12], mouth[16])
    mar = (A + B + C) / (3.0 * D)
    return mar


def get_head_pose(shape, size):
    image_points = np.array([
        shape[30],  # Nose tip
        shape[8],   # Chin
        shape[36],  # Left eye left corner
        shape[45],  # Right eye right corner
        shape[48],  # Left mouth corner
        shape[54],  # Right mouth corner
    ], dtype="double")

    model_points = np.array([
        [0.0, 0.0, 0.0],        # Nose tip
        [0.0, -63.6, -12.5],    # Chin
        [-43.3, 32.7, -26.0],   # Left eye left corner
        [43.3, 32.7, -26.0],    # Right eye right corner
        [-28.9, -28.9, -24.1],  # Left mouth corner
        [28.9, -28.9, -24.1],   # Right mouth corner
    ])

    focal_length = size[1]
    center = (size[1] / 2, size[0] / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    rotation_mat, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = np.hstack((rotation_mat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch, yaw, roll = [float(angle) for angle in euler_angles]
    return pitch, yaw, roll


def calculate_perclos(history, now):
    while history and history[0][0] < now - WINDOW_SECONDS:
        history.popleft()

    if not history:
        return 0.0

    closed_time = 0.0
    prev_ts, prev_closed = history[0]

    for ts, closed in list(history)[1:]:
        interval = ts - prev_ts
        if prev_closed:
            closed_time += interval
        prev_ts, prev_closed = ts, closed

    interval = now - history[-1][0]
    if history[-1][1]:
        closed_time += interval

    return min(closed_time / WINDOW_SECONDS, 1.0)


def load_training_data(path):
    features = []
    labels = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                feature = [
                    float(row['ear']),
                    float(row['mar']),
                    float(row['perclos']),
                    float(row['blink_rate']),
                    float(row['avg_blink_duration']),
                    float(row['pitch']),
                    float(row['roll']),
                ]
                features.append(feature)
                labels.append(row['label'].strip())
            except KeyError:
                raise ValueError('Training CSV must contain columns: ear, mar, perclos, blink_rate, avg_blink_duration, pitch, roll, label')
            except ValueError:
                continue
    return np.array(features), np.array(labels)


def save_ml_model(model, encoder, path):
    with open(path, 'wb') as f:
        pickle.dump({'model': model, 'encoder': encoder}, f)


def load_ml_model(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['encoder']


def train_ml_model(train_path, model_path):
    print(f"[INFO] Training ML model from {train_path}...")
    X, y = load_training_data(train_path)
    if X.size == 0:
        raise ValueError('No valid training data found.')

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("[INFO] Training complete. Test classification report:")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    save_ml_model(model, encoder, model_path)
    print(f"[INFO] Saved trained model to {model_path}")
    return model, encoder


def predict_label(model, encoder, feature_vector):
    pred = model.predict(feature_vector)
    return encoder.inverse_transform(pred)[0]


def append_training_sample(path, feature_vector, label):
    file_exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['ear', 'mar', 'perclos', 'blink_rate', 'avg_blink_duration', 'pitch', 'roll', 'label'])
        writer.writerow(feature_vector + [label])


def calculate_brightness(frame):
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    return np.mean(gray)


def log_event(log_path, event_type, timestamp, details=""):
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, event_type, details])


def calculate_safety_score(log_path):
    events = []
    if os.path.exists(log_path):
        with open(log_path, newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                if row:
                    events.append(row[1])  # event_type
    total_events = len(events)
    if total_events == 0:
        return 100
    # Simple score: 100 - (events * 10), min 0
    score = max(0, 100 - total_events * 10)
    return score


EAR_THRESHOLD = 0.25
EYE_CLOSED_MIN_DURATION = 0.35
WINDOW_SECONDS = 60.0
PERCLOS_THRESHOLD = 0.25
BLINK_RATE_THRESHOLD = 10
LONG_BLINK_DURATION = 0.20
HEAD_PITCH_THRESHOLD = 12.0
HEAD_PITCH_RATE_THRESHOLD = 8.0
HEAD_PITCH_RATE_WINDOW = 1.0
HEAD_ROLL_THRESHOLD = 15.0
HEAD_POSE_SECONDS = 2.0

MAR_THRESHOLD = 0.75
MAR_CONSEC_FRAMES = 15

ALARM_PATH = os.path.join(os.path.dirname(__file__), "alarm.mp3")
SOFT_BEEP_PATH = os.path.join(os.path.dirname(__file__), "beep.wav")  # Assume a soft beep file
LOG_PATH = os.path.join(os.path.dirname(__file__), "drowsiness_log.csv")
ALARM_DURATION = 300  # 5 minutes (in seconds); can be adjusted or set None
ML_MODEL_PATH = os.path.join(os.path.dirname(__file__), "drowsiness_model.pkl")

alarm_on = False
alarm_start_time = None
alarm_type = None  # 'soft' or 'loud'
current_volume = 0.5

eyeblink_history = deque()
blink_timestamps = deque()
blink_durations = deque()
current_blink_start = None
prev_eye_closed = False
eye_closed_start_time = None
head_pose_alert_start = None
head_pitch_history = deque()
prediction_history = deque(maxlen=10)
ml_model = None
ml_encoder = None


yawn_counter = 0

yawn_alert = False

parser = argparse.ArgumentParser(description="Driver drowsiness detection with low-light and ML integration")
parser.add_argument("--ir", action="store_true", help="Enable IR/low-light preprocessing mode")
parser.add_argument("--train-data", help="Train an ML model from a CSV dataset")
parser.add_argument("--model", default=ML_MODEL_PATH, help="Path to load/save the ML model")
parser.add_argument("--use-ml", action="store_true", help="Use a trained ML model for online drowsiness inference")
parser.add_argument("--collect-data", help="Record labeled features to CSV while running")
args = parser.parse_args()
IR_MODE = args.ir
MODEL_PATH = args.model
USE_ML = args.use_ml
TRAIN_DATA = args.train_data
COLLECT_DATA_PATH = args.collect_data

if TRAIN_DATA:
    train_ml_model(TRAIN_DATA, MODEL_PATH)
    if not USE_ML:
        sys.exit(0)

if USE_ML:
    if os.path.exists(MODEL_PATH):
        ml_model, ml_encoder = load_ml_model(MODEL_PATH)
        print(f"[INFO] Loaded ML model from {MODEL_PATH}")
    else:
        raise FileNotFoundError(f"ML model not found at {MODEL_PATH}. Train one first with --train-data.")

print("[INFO] Loading models...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

print("[INFO] Starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(1.0)

pygame.mixer.init()
if not os.path.exists(ALARM_PATH):
    raise FileNotFoundError(f"Alarm file not found: {ALARM_PATH}")
pygame.mixer.music.load(ALARM_PATH)

# GUI Setup
root = tk.Tk()
root.title("Driver Drowsiness Detection Dashboard")
root.geometry("800x600")

# EAR and MAR plots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 4))
ax1.set_title("EAR over time")
ax1.set_ylim(0, 1)
ax2.set_title("MAR over time")
ax2.set_ylim(0, 1)
ear_data = []
mar_data = []
time_data = []

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

# Key handling
key_pressed = None
def on_key(event):
    global key_pressed
    key_pressed = event.char.lower()
root.bind('<Key>', on_key)

root.update()  # Initialize the window
root.deiconify()  # Make sure the window is visible

def update_gui(frame, ear, mar, now):
    # Update plots
    ear_data.append(ear)
    mar_data.append(mar)
    time_data.append(now)
    if len(ear_data) > 100:
        ear_data.pop(0)
        mar_data.pop(0)
        time_data.pop(0)
    ax1.clear()
    ax1.plot(time_data, ear_data, 'b-')
    ax1.set_title("EAR over time")
    ax1.set_ylim(0, 1)
    ax2.clear()
    ax2.plot(time_data, mar_data, 'r-')
    ax2.set_title("MAR over time")
    ax2.set_ylim(0, 1)
    canvas.draw()

    root.update_idletasks()
    root.update()

while True:
    frame = vs.read()
    frame = cv2.resize(frame, (450, 300))
    gray = preprocess_frame(frame, IR_MODE)
    now = time.time()

    brightness = calculate_brightness(frame)
    is_night = brightness < 100  # Adjust threshold as needed

    # Adjust thresholds for day/night
    perclos_thresh = PERCLOS_THRESHOLD * (0.8 if is_night else 1.0)  # More sensitive at night
    ear_thresh = EAR_THRESHOLD * (0.9 if is_night else 1.0)

    rects = detector(gray, 0)
    drowsy_alert = False
    head_pose_alert = False
    blink_rate = 0
    avg_blink_duration = 0.0
    perclos = calculate_perclos(eyeblink_history, now)
    ear = 0.0
    mar = 0.0

    if len(rects) > 0:
        rect = rects[0]
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        leftHull = cv2.convexHull(leftEye)
        rightHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)

        eye_closed = ear < ear_thresh
        if eye_closed:
            if eye_closed_start_time is None:
                eye_closed_start_time = now
            stable_eye_closed = now - eye_closed_start_time >= EYE_CLOSED_MIN_DURATION
        else:
            eye_closed_start_time = None
            stable_eye_closed = False

        eyeblink_history.append((now, stable_eye_closed))

        if stable_eye_closed and not prev_eye_closed:
            current_blink_start = now
        elif not stable_eye_closed and prev_eye_closed and current_blink_start is not None:
            duration = now - current_blink_start
            if 0.03 < duration < 2.0:
                blink_timestamps.append(now)
                blink_durations.append((now, duration))
            current_blink_start = None

        prev_eye_closed = stable_eye_closed

        while blink_timestamps and blink_timestamps[0] < now - WINDOW_SECONDS:
            blink_timestamps.popleft()
        while blink_durations and blink_durations[0][0] < now - WINDOW_SECONDS:
            blink_durations.popleft()

        blink_rate = len(blink_timestamps)
        if blink_durations:
            avg_blink_duration = sum(d for _, d in blink_durations) / len(blink_durations)

        perclos = calculate_perclos(eyeblink_history, now)
        if perclos >= perclos_thresh:
            drowsy_alert = True

        if blink_rate < BLINK_RATE_THRESHOLD and avg_blink_duration > LONG_BLINK_DURATION:
            drowsy_alert = True
            cv2.putText(frame, "FATIGUE WARNING", (50, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

        pitch, yaw, roll = get_head_pose(shape, frame.shape)
        head_pitch_history.append((now, pitch))
        while head_pitch_history and head_pitch_history[0][0] < now - HEAD_PITCH_RATE_WINDOW:
            head_pitch_history.popleft()

        pitch_rate = 0.0
        if len(head_pitch_history) > 1:
            oldest_ts, oldest_pitch = head_pitch_history[0]
            pitch_rate = (pitch - oldest_pitch) / max(0.001, now - oldest_ts)

        falling_head = pitch > HEAD_PITCH_THRESHOLD or pitch_rate < -HEAD_PITCH_RATE_THRESHOLD  # Negative for downward
        side_tilt = abs(roll) > HEAD_ROLL_THRESHOLD

        if falling_head or side_tilt:
            if head_pose_alert_start is None:
                head_pose_alert_start = now
            elif now - head_pose_alert_start >= HEAD_POSE_SECONDS:
                head_pose_alert = True
                drowsy_alert = True
                cv2.putText(frame, "HEAD FALL ALERT - Go wash your face!", (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                log_event(LOG_PATH, "head_pose_alert", now, f"pitch={pitch:.1f}, roll={roll:.1f}")
        else:
            head_pose_alert_start = None

        mouth = shape[48:68]
        mar = mouth_aspect_ratio(mouth)

        predicted_label = None
        if USE_ML and ml_model is not None:
            feature_vector = np.array([[ear, mar, perclos, blink_rate, avg_blink_duration, pitch, roll]])
            predicted_label = predict_label(ml_model, ml_encoder, feature_vector)
            prediction_history.append(predicted_label)
            smoothed_label = max(set(prediction_history), key=prediction_history.count)
            cv2.putText(frame, f"ML: {smoothed_label}", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if smoothed_label.lower() in {"drowsy", "yawning"}:
                drowsy_alert = True

        if mar > MAR_THRESHOLD:
            yawn_counter += 1
            if yawn_counter >= MAR_CONSEC_FRAMES:
                yawn_alert = True
                drowsy_alert = True
                cv2.putText(frame, "YAWN ALERT!", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            if yawn_alert:
                pygame.mixer.music.stop()
                alarm_on = False
                alarm_type = None
                current_volume = 0.5
            yawn_counter = 0
            yawn_alert = False

        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (300, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"PERCLOS: {perclos:.2f}", (300, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Blink/min: {blink_rate}", (300, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Blink dur: {avg_blink_duration:.2f}s", (300, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Pose P/Y/R: {pitch:.1f}/{yaw:.1f}/{roll:.1f}", (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        if yawn_alert and not alarm_on:
            alarm_type = 'soft'
            alarm_on = True
            alarm_start_time = now
            if os.path.exists(SOFT_BEEP_PATH):
                pygame.mixer.music.load(SOFT_BEEP_PATH)
            else:
                pygame.mixer.music.load(ALARM_PATH)  # Fallback
            pygame.mixer.music.set_volume(0.3)
            pygame.mixer.music.play(loops=-1)
            log_event(LOG_PATH, "yawn_alert", now, f"brightness={brightness:.1f}")
        elif perclos >= perclos_thresh and not alarm_on:
            alarm_type = 'loud'
            alarm_on = True
            alarm_start_time = now
            pygame.mixer.music.load(ALARM_PATH)
            pygame.mixer.music.set_volume(current_volume)
            pygame.mixer.music.play(loops=-1)
            log_event(LOG_PATH, "perclos_alert", now, f"perclos={perclos:.2f}, brightness={brightness:.1f}")
        elif not (perclos >= perclos_thresh or yawn_alert) and alarm_on:
            pygame.mixer.music.stop()
            alarm_on = False
            alarm_type = None
            current_volume = 0.5  # Reset volume
            # Simple refresh detection: if metrics improve significantly
            if perclos < 0.1 and blink_rate > 15:
                cv2.putText(frame, "Refreshed! Face washed?", (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Volume control for loud alarm
        if alarm_on and alarm_type == 'loud' and alarm_start_time:
            elapsed = now - alarm_start_time
            new_volume = min(1.0, 0.5 + elapsed * 0.01)  # Increase over time
            if new_volume != current_volume:
                pygame.mixer.music.set_volume(new_volume)
                current_volume = new_volume
    else:
        prev_eye_closed = False
        current_blink_start = None
        yawn_counter = 0
        cv2.putText(frame, "NO FACE DETECTED", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)
    update_gui(frame, ear, mar, now)

    if COLLECT_DATA_PATH and len(rects) > 0:
        cv2.putText(frame, "Collect: N=normal, Y=yawning, D=drowsy", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    if COLLECT_DATA_PATH and len(rects) > 0 and key in {ord('n'), ord('y'), ord('d')}:
        label = 'normal' if key == ord('n') else 'yawning' if key == ord('y') else 'drowsy'
        features = [ear, mar, perclos, blink_rate, avg_blink_duration, pitch, roll]
        append_training_sample(COLLECT_DATA_PATH, features, label)
        print(f"[INFO] Saved sample with label '{label}' to {COLLECT_DATA_PATH}")

cv2.destroyAllWindows()
root.destroy()
vs.stop()
pygame.mixer.music.stop()
pygame.quit()

# Calculate and display safety score
safety_score = calculate_safety_score(LOG_PATH)
print(f"[INFO] Session ended. Driver Safety Score: {safety_score}/100")