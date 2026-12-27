import cv2
import mediapipe as mp
import time
from collections import deque

# -------------------------------
# 1. INITIALIZE MEDIAPIPE
# -------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# -------------------------------
# 2. INITIALIZE WEBCAM
# -------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam could not be opened!")
    detector.close()
    raise SystemExit

# Store recent wrist positions
positions = deque(maxlen=8)

# Gesture settings
MOVEMENT_THRESHOLD = 0.10
COOLDOWN = 1.0

last_gesture_time = 0
gesture = "WAITING FOR HAND"

# Landmark connections
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

connections = HandLandmarksConnections.HAND_CONNECTIONS

# -------------------------------
# 3. MAIN LOOP
# -------------------------------

try:
    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000

        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        height, width, _ = frame.shape

        current_time = time.monotonic()

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Get wrist position
            wrist_x = hand[0].x

            positions.append(wrist_x)

            # Draw landmarks
            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Draw hand connections
            for connection in connections:

                start = hand[connection.start]
                end = hand[connection.end]

                p1 = (
                    int(start.x * width),
                    int(start.y * height)
                )

                p2 = (
                    int(end.x * width),
                    int(end.y * height)
                )

                cv2.line(
                    frame,
                    p1,
                    p2,
                    (255, 0, 0),
                    2
                )

            # -------------------------------
            # 4. RECOGNIZE MOVEMENT
            # -------------------------------

            if len(positions) == positions.maxlen:

                movement = positions[-1] - positions[0]

                if current_time - last_gesture_time > COOLDOWN:

                    if movement > MOVEMENT_THRESHOLD:

                        gesture = "RIGHT - NEXT PAGE"
                        last_gesture_time = current_time

                    elif movement < -MOVEMENT_THRESHOLD:

                        gesture = "LEFT - PREVIOUS PAGE"
                        last_gesture_time = current_time

        else:
            positions.clear()
            gesture = "WAITING FOR HAND"

        # -------------------------------
        # 5. DISPLAY RESULT
        # -------------------------------

        cv2.rectangle(
            frame,
            (0, 0),
            (width, 65),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            gesture,
            (20, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
