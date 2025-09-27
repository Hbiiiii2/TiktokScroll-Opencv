import cv2
import mediapipe as mp
import pyautogui as pg
import time
import collections
import argparse
import sys

# Performance tweaks
cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(1)
except Exception:
    pass

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Exponential Moving Average helper
class EMA:
    def __init__(self, alpha=0.5, init=None):
        self.alpha = alpha
        self.v = init
    def update(self, x):
        if self.v is None:
            self.v = x
        else:
            self.v = self.alpha*self.v + (1.0-self.alpha)*x
        return self.v
    def value(self):
        return self.v if self.v is not None else 0.0

def build_parser():
    p = argparse.ArgumentParser(description="Smooth & light hand gesture detector (FIST / INDEX+MIDDLE)")
    p.add_argument("--nodraw", action="store_true", help="Disable landmark drawing to save CPU")
    p.add_argument("--cam", type=int, default=0, help="Camera index")
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=360, help="Capture height")
    p.add_argument("--alpha", type=float, default=0.55, help="EMA alpha (higher = smoother, slower)")
    p.add_argument("--cooldown", type=float, default=0.9, help="Cooldown seconds after triggering scroll/press")
    p.add_argument("--confidence", type=float, default=0.6, help="min_detection_confidence & min_tracking_confidence")
    return p

def gesture_from_landmarks_ema(ema_map):
    # Determine extended based on smoothed tip.y vs pip.y
    def is_up(tip_key, pip_key):
        return ema_map[tip_key].value() < ema_map[pip_key].value()

    index_up  = is_up("8", "6")
    middle_up = is_up("12", "10")
    ring_up   = is_up("16", "14")
    pinky_up  = is_up("20", "18")

    if index_up and middle_up and (not ring_up) and (not pinky_up):
        return "MIDDLE UP (Scroll)"
    if (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up):
        return "FIST"
    return ""

def main():
    args = build_parser().parse_args()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[ERR] Webcam not found.")
        return

    # Smoothed y positions for tips & PIPs we care about
    keys = ["6","8","10","12","14","16","18","20"]
    ema = {k: EMA(alpha=args.alpha) for k in keys}

    last_trigger = 0.0

    with mp_hands.Hands(
        model_complexity=0,           # fastest
        max_num_hands=1,
        min_detection_confidence=args.confidence,
        min_tracking_confidence=args.confidence
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Small frame, flip, convert
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            res = hands.process(rgb)

            gesture = ""

            if res.multi_hand_landmarks:
                handLms = res.multi_hand_landmarks[0]

                # Update EMA for the selected landmarks
                lm = handLms.landmark
                for k in keys:
                    idx = int(k)
                    ema[k].update(lm[idx].y)

                # Draw landmarks only if requested
                if not args.nodraw:
                    mp_draw.draw_landmarks(
                        frame,
                        handLms,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                gesture = gesture_from_landmarks_ema(ema)

                # Debounce & trigger action
                now = time.time()
                if gesture == "INDEX+MIDDLE UP" and (now - last_trigger) > args.cooldown:
                    # More browser-friendly than scroll() on some sites
                    pg.press("pagedown")
                    last_trigger = now

            # UI text
            if gesture:
                cv2.putText(frame, gesture, (18, 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4, cv2.LINE_AA)
                cv2.putText(frame, gesture, (18, 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2, cv2.LINE_AA)

            cv2.putText(frame, "q to quit | --nodraw to boost FPS",
                        (18, frame.shape[0]-16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

            cv2.imshow("Hand Gesture (Smooth & Light)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
