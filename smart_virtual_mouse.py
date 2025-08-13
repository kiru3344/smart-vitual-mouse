import cv2
import time
import math
import numpy as np
import pyautogui
import mediapipe as mp

# --- Constants ---
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
SCREEN_W, SCREEN_H = pyautogui.size()
SMOOTHING = 0.3
MOVE_MARGIN = 120
PINCH_LEFT_THRESH = 40
PINCH_RIGHT_THRESH = 40
PINCH_DRAG_HOLD = 0.3
CLICK_COOLDOWN = 0.5
SCROLL_SENS = 2
DRAW_UI = True
VELOCITY_THRESHOLD = 5  # Lower threshold for smoother cursor movement

# --- Setup pyautogui ---
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

# --- Initialize MediaPipe Hands ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def lerp(a, b, t):
    return a + (b - a) * t

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# Cursor and gesture state
cursor_x, cursor_y = SCREEN_W // 2, SCREEN_H // 2
last_click_time = 0
dragging = False
pinch_start_time = None
last_scroll_y = None

# For visual click feedback
click_feedback_time = 0
click_feedback_duration = 0.15
click_feedback_pos = (0, 0)
click_type = None

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

if not cap.isOpened():
    raise RuntimeError("Could not open camera.")

print("Smart Virtual Mouse running. Press 'q' to quit.")

prev_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        h, w = frame.shape[:2]

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]

            pts = {i: (int(lm.x * w), int(lm.y * h)) for i, lm in enumerate(hand_landmarks.landmark)}

            p_thumb = pts[4]
            p_index = pts[8]
            p_middle = pts[12]

            # Clamp index fingertip inside margins to reduce jitter on edges
            ix = clamp(p_index[0], MOVE_MARGIN, w - MOVE_MARGIN)
            iy = clamp(p_index[1], MOVE_MARGIN, h - MOVE_MARGIN)

            # Normalize index position inside inner box
            nx = (ix - MOVE_MARGIN) / (w - 2 * MOVE_MARGIN)
            ny = (iy - MOVE_MARGIN) / (h - 2 * MOVE_MARGIN)

            target_x = int(nx * SCREEN_W)
            target_y = int(ny * SCREEN_H)

            # Calculate cursor velocity
            velocity = distance((cursor_x, cursor_y), (target_x, target_y))

            # Update cursor only if velocity is above threshold (reduce jitter but allow small movement)
            if velocity > VELOCITY_THRESHOLD or not dragging:
                cursor_x = int(lerp(cursor_x, target_x, 1 - SMOOTHING))
                cursor_y = int(lerp(cursor_y, target_y, 1 - SMOOTHING))
                pyautogui.moveTo(cursor_x, cursor_y)

            d_thumb_index = distance(p_thumb, p_index)
            d_index_middle = distance(p_index, p_middle)

            now = time.time()

            # Dragging logic: pinch thumb+index and hold
            if d_thumb_index < PINCH_LEFT_THRESH:
                if pinch_start_time is None:
                    pinch_start_time = now
                elif not dragging and (now - pinch_start_time) >= PINCH_DRAG_HOLD:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False
                pinch_start_time = None

            # Click logic: avoid clicking if dragging and respect cooldown
            if not dragging and (now - last_click_time) >= CLICK_COOLDOWN:
                # Left click: thumb-index pinch but short tap (no hold)
                if d_thumb_index < PINCH_LEFT_THRESH:
                    # To avoid multiple clicks, click only once when pinch just started
                    if pinch_start_time and (now - pinch_start_time) < PINCH_DRAG_HOLD:
                        pyautogui.click(button='left')
                        last_click_time = now
                        click_feedback_time = now
                        click_feedback_pos = (cursor_x, cursor_y)
                        click_type = 'left'
                        pinch_start_time = None  # reset to avoid multiple clicks

                # Right click: index-middle pinch (no dragging)
                elif d_index_middle < PINCH_RIGHT_THRESH:
                    pyautogui.click(button='right')
                    last_click_time = now
                    click_feedback_time = now
                    click_feedback_pos = (cursor_x, cursor_y)
                    click_type = 'right'

            # Scroll mode detection:
            index_up = pts[8][1] < pts[6][1]
            middle_up = pts[12][1] < pts[10][1]
            ring_up = pts[16][1] < pts[14][1]
            pinky_up = pts[20][1] < pts[18][1]

            scroll_mode = index_up and middle_up and not ring_up and not pinky_up

            if scroll_mode:
                if last_scroll_y is not None:
                    dy = iy - last_scroll_y
                    if abs(dy) > 2:
                        pyautogui.scroll(int(-dy * SCROLL_SENS))
                last_scroll_y = iy
            else:
                last_scroll_y = None

            # Draw UI
            if DRAW_UI:
                status_text = "MOVE"
                color = (255, 255, 255)
                if dragging:
                    status_text = "DRAG"
                    color = (0, 255, 255)
                elif scroll_mode:
                    status_text = "SCROLL"
                    color = (0, 255, 0)

                cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                cv2.circle(frame, p_index, 10, (255, 200, 0), -1)
                cv2.circle(frame, p_thumb, 8, (0, 200, 255), -1)
                cv2.circle(frame, p_middle, 8, (0, 150, 255), -1)
                cv2.line(frame, p_thumb, p_index, (0, 255, 255), 2)
                cv2.line(frame, p_index, p_middle, (0, 255, 0), 2)
                cv2.rectangle(frame, (MOVE_MARGIN, MOVE_MARGIN), (w - MOVE_MARGIN, h - MOVE_MARGIN), (180, 180, 180), 1)

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=1),
                    connection_drawing_spec=mp_draw.DrawingSpec(color=(120, 120, 120), thickness=2)
                )

                # Click feedback circle
                if click_feedback_time and (now - click_feedback_time) < click_feedback_duration:
                    alpha = 1 - (now - click_feedback_time) / click_feedback_duration
                    radius = int(30 * alpha)
                    overlay = frame.copy()
                    if click_type == 'left':
                        cv2.circle(overlay, click_feedback_pos, radius, (0, 255, 0), 2)
                    else:
                        cv2.circle(overlay, click_feedback_pos, radius, (0, 0, 255), 2)
                    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

                # FPS counter - update every frame safely
                curr_time = time.time()
                dt = curr_time - prev_time
                if dt > 0:
                    fps = 1 / dt
                prev_time = curr_time
                cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        else:
            # Hand lost: release drag if needed
            if dragging:
                pyautogui.mouseUp()
                dragging = False
            pinch_start_time = None
            last_scroll_y = None

            # Show neutral cursor FPS even without hand
            curr_time = time.time()
            dt = curr_time - prev_time
            if dt > 0:
                fps = 1 / dt
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # Instruction text
        cv2.putText(
            frame,
            "Smart Virtual Mouse - pinch T+I=Left, I+M=Right, hold T+I=Drag, I+M up=Scroll, 'q'=quit",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (230, 230, 230),
            1
        )

        cv2.imshow("Smart Virtual Mouse", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    if dragging:
        pyautogui.mouseUp()
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
