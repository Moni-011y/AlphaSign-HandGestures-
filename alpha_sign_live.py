# AlphaSign Live: A–Z hand gesture to text (OpenCV + Mediapipe)
# Author: Starter template
# Requirements: pip install opencv-python mediapipe numpy

import cv2
import mediapipe as mp
import numpy as np
import json
import time
from collections import deque

BIT_ORDER = ["thumb", "index", "middle", "ring", "pinky"]  # [T,I,M,R,P]

def load_mapping(path="gesture_map.json"):
    with open(path, "r") as f:
        data = json.load(f)
    letter_map = {k: v for k, v in data["letters"].items()}
    control_map = {k: v for k, v in data["controls"].items()}
    return letter_map, control_map

def is_right_hand(handedness_label):
    # Mediapipe labels hands as "Left" or "Right" from the user's perspective
    return handedness_label == "Right"

def finger_states_from_landmarks(landmarks, image_w, image_h, right_hand=True):
    """
    Compute finger up/down states from hand landmarks.
    Returns a bitstring 'T I M R P' (e.g., '01001').
    Approach:
    - Thumb: compare tip.x to MCP.x (different rule per hand due to orientation)
    - Other fingers: tip.y is above (less than) PIP.y -> finger up
    """
    # Landmarks index reference (Mediapipe):
    # Thumb: CMC 1, MCP 2, IP 3, TIP 4
    # Index: MCP 5, PIP 6, DIP 7, TIP 8
    # Middle: 9-12, Ring: 13-16, Pinky: 17-20

    lm = landmarks  # normalized
    # Convert to pixels for robustness
    def px(i):
        return int(lm[i].x * image_w), int(lm[i].y * image_h)

    # Thumb logic: compare tip to mcp along x-axis depending on hand
    thumb_tip_x, thumb_tip_y = px(4)
    thumb_mcp_x, thumb_mcp_y = px(2)
    if right_hand:
        thumb_up = thumb_tip_x > thumb_mcp_x + 5  # margin
    else:
        thumb_up = thumb_tip_x < thumb_mcp_x - 5

    # Index, Middle, Ring, Pinky: tip above PIP (y smaller)
    def is_up(tip_idx, pip_idx):
        tip_x, tip_y = px(tip_idx)
        pip_x, pip_y = px(pip_idx)
        return tip_y < pip_y - 10  # margin in pixels

    index_up = is_up(8, 6)
    middle_up = is_up(12, 10)
    ring_up = is_up(16, 14)
    pinky_up = is_up(20, 18)

    bits = [
        1 if thumb_up else 0,
        1 if index_up else 0,
        1 if middle_up else 0,
        1 if ring_up else 0,
        1 if pinky_up else 0,
    ]
    return "".join(str(b) for b in bits)

def draw_hud(frame, text_buffer, current_bits, current_char, fps, tip=None):
    h, w = frame.shape[:2]

    # Draw header background
    cv2.rectangle(frame, (0, 0), (w, 110), (0, 0, 0), -1)
    cv2.putText(frame, "AlphaSign Live (A-Z Hand -> Text)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # -------- MULTILINE TEXT WRAP --------
    max_chars_per_line = max(1, w // 15)   # approx chars that fit per line
    lines = [text_buffer[i:i+max_chars_per_line] for i in range(0, len(text_buffer), max_chars_per_line)]

    # Draw each line separately
    for i, line in enumerate(lines[-4:]):  # show last 4 lines only
        y = 60 + i * 25
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # Draw status info
    status = f"Bits: {current_bits}  Char: {current_char or '-'}  FPS: {fps:.1f}"
    cv2.putText(frame, status, (10, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)

    if tip:
        cv2.putText(frame, tip, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 180), 2, cv2.LINE_AA)

    return frame


def main():
    letter_map, control_map = load_mapping("gesture_map.json")
    # Invert to map bits -> symbol
    bits_to_letter = {bits: ch for bits, ch in letter_map.items()}
    bits_to_ctrl = {bits: ctrl for bits, ctrl in control_map.items()}

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return
    # ↓ Optimize resolution to reduce CPU load (helps screen recording)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)   # limit FPS to 30


    text_buffer = ""
    last_emit_time = 0.0
    emit_cooldown = 0.6  # seconds to avoid rapid duplicates
    last_bits = None
    last_char = None
    bits_streak = 0
    min_streak_frames = 3  # require stable bits N frames

    fps_clock = deque(maxlen=20)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        tip = "Hold a gesture steady for ~0.5s. Press 'C' to clear, 'Esc' to quit."
        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            current_bits = "-----"
            current_char = None

            if result.multi_hand_landmarks and result.multi_handedness:
                hand_landmarks = result.multi_hand_landmarks[0]
                handedness_label = result.multi_handedness[0].classification[0].label
                right = True if handedness_label == "Right" else False

                current_bits = finger_states_from_landmarks(hand_landmarks.landmark, w, h, right_hand=right)

                # draw landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                # determine letter or control
                symbol = None
                if current_bits in bits_to_letter:
                    symbol = bits_to_letter[current_bits]
                elif current_bits in bits_to_ctrl:
                    symbol = bits_to_ctrl[current_bits]

                # streak logic for stability
                if current_bits == last_bits:
                    bits_streak += 1
                else:
                    bits_streak = 1
                last_bits = current_bits

                # emit if stable enough and cooldown passed
                now = time.time()
                if symbol and bits_streak >= min_streak_frames and (now - last_emit_time) >= emit_cooldown:
                    if symbol == "space":
                        text_buffer += " "
                        current_char = "[SPACE]"
                    elif symbol == "bksp":
                        text_buffer = text_buffer[:-1]
                        current_char = "[BKSP]"
                    elif symbol == "noop":
                        current_char = None
                    else:
                        text_buffer += symbol
                        current_char = symbol
                    last_emit_time = now
                    last_char = current_char

            # FPS
            fps_clock.append(1.0 / max(1e-6, time.time() - t0))
            fps = sum(fps_clock) / len(fps_clock)

            frame = draw_hud(frame, text_buffer, current_bits, last_char, fps, tip=tip)
            cv2.imshow("AlphaSign Live — Hand Gesture to Text", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key in (ord('c'), ord('C')):
                text_buffer = ""

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
