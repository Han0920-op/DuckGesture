import argparse
from collections import deque
import json
from pathlib import Path
import time

from .core import VERSION, DURATION, LABELS, MAX_GAP, Gate, Predictor, features, save_sample


def camera(args):
    import cv2
    import mediapipe as mp

    collecting = args.mode == "collect"
    predictor = None if collecting else Predictor(args.model)
    gate = None if collecting else Gate(args.threshold)
    history = deque()
    selected = LABELS[0]
    if collecting:
        counts = {s: len(list((args.data / s).glob("*.npz"))) for s in LABELS}
    recording = False
    last_side = None
    message = "Ready"
    cap = cv2.VideoCapture(args.device)
    try:
        if not cap.isOpened():
            raise SystemExit("Cannot open camera. Check --device and permissions.")
        with mp.solutions.hands.Hands(max_num_hands=1) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("Camera frame unavailable")
                now = time.monotonic()
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                detected = bool(result.multi_hand_landmarks)
                side = result.multi_handedness[0].classification[0].label if detected else None
                if not detected or side != last_side or (history and now-history[-1][0] > MAX_GAP):
                    history.clear()
                    if recording:
                        message = "Recording cancelled: tracking interrupted"
                    recording = False
                last_side = side
                label, score = "none", 0.
                if detected:
                    hand = result.multi_hand_landmarks[0]
                    mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                    if recording or not collecting:
                        aspect = frame.shape[0] / frame.shape[1]
                        history.append((now, [[p.x, p.y*aspect, p.z] for p in hand.landmark]))
                        while len(history) > 2 and history[1][0] <= now-DURATION:
                            history.popleft()
                        if now-history[0][0] >= DURATION:
                            times, points = zip(*history)
                            try:
                                vector = features(times, points, VERSION if collecting else predictor.version)
                            except ValueError:
                                message = "Tracking quality too low"
                            else:
                                if collecting:
                                    save_sample(args.data, args.subject, args.session, selected, times, points)
                                    counts[selected] += 1
                                    message = "Saved " + selected
                                else:
                                    label, score = predictor.predict(vector)
                            if collecting:
                                recording = False
                                history.clear()
                if collecting:
                    lines = ["1-5 select | SPACE record | ESC quit",
                             "  ".join(f"{i+1}:{s}={counts[s]}" for i,s in enumerate(LABELS)),
                             f"{selected} | " + ("Recording..." if recording else message)]
                else:
                    event = gate.update(label, score, now)
                    if event:
                        print(json.dumps(event), flush=True)
                    lines = [f"{label} {score:.2f}", "ESC quit"]
                for i, line in enumerate(lines):
                    cv2.putText(frame, line, (8, 24+i*27), cv2.FONT_HERSHEY_SIMPLEX,
                                0.52, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.imshow("DuckGesture 2", frame)
                key = cv2.waitKey(1) & 255
                if key == 27:
                    break
                if collecting and not recording:
                    if ord("1") <= key <= ord("5"):
                        selected = LABELS[key-ord("1")]
                    if key == 32 and detected:
                        recording = True
                        history.clear()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--subject", required=True)
    collect.add_argument("--session", required=True)
    train_parser = sub.add_parser("train")
    split = train_parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--test-subject", action="append")
    split.add_argument("--test-session", action="append")
    infer = sub.add_parser("infer")
    for p in (collect, infer):
        p.add_argument("--device", type=int, default=0)
    infer.add_argument("--threshold", type=float, default=.8)
    for p in (collect, train_parser):
        p.add_argument("--data", type=Path, default=Path("gesture-data"))
    for p in (infer, train_parser):
        p.add_argument("--model", type=Path, default=Path("gesture-model/custom.npz"))
    args = parser.parse_args()
    if args.mode == "train":
        from .train import train
        print(json.dumps(train(args.data, args.model, args.test_subject, args.test_session), indent=2))
    else:
        if args.mode == "collect" and not (args.subject.strip() and args.session.strip()):
            parser.error("Subject and session must be nonempty")
        if args.mode == "infer" and not 0 <= args.threshold <= 1:
            parser.error("--threshold must be between 0 and 1")
        camera(args)


if __name__ == "__main__":
    main()
