import argparse
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
import time

import cv2

from .display import ACTION, render, stage
from .interaction import Interaction, VirtualDuck
from .vision import Observation, observations

WINDOW = "DuckGesture | Interaction Lab"
V2 = Path(__file__).resolve().parents[1] / "gesture-model" / "v2.npz"


def run(args):
    stop = Event()
    lock = Lock()
    latest = Observation(None, "none", 0., "STARTING", time.monotonic(), 0.)
    errors = []

    def capture():
        nonlocal latest
        try:
            for observation in observations(args.device, args.model, stop):
                with lock:
                    latest = observation
        except Exception as exc:
            errors.append(exc)
            stop.set()

    duck = VirtualDuck()
    control = Interaction(duck, args.threshold)
    log = deque(maxlen=3)
    background = stage()
    worker = None
    previous = None
    started = time.monotonic()
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1200, 720)
        if not args.simulate:
            worker = Thread(target=capture, daemon=True)
            worker.start()
        while not stop.is_set():
            now = time.monotonic()
            if args.simulate:
                sequence = ("none","beckon","none","wave","none","palm_stop","none","thumb_up")
                label = sequence[int((now-started)/2.6)%len(sequence)]
                obs = Observation(None,label,.96,"SIMULATED",now,0.)
            else:
                with lock:
                    obs = latest
            if previous != obs.timestamp:
                event = control.observe(obs.label,obs.confidence,obs.timestamp)
                if event:
                    log.appendleft(f'{time.strftime("%H:%M:%S")}     {event["gesture"]}   /   '
                                   f'{ACTION[event["event"]]}    {event["confidence"]:.0%}')
                previous = obs.timestamp
            panel = render(background,obs,duck.pose(now),log,args.model.stem.upper(),args.simulate)
            cv2.imshow(WINDOW,panel)
            if cv2.waitKey(16) & 255 == 27 or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        stop.set()
        if worker:
            worker.join(timeout=2)
        cv2.destroyAllWindows()
    if errors:
        raise SystemExit(str(errors[0]))


def main():
    parser = argparse.ArgumentParser(description="DuckGesture virtual robot demo")
    parser.add_argument("--model",type=Path,default=V2)
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--threshold",type=float,default=.8)
    parser.add_argument("--simulate",action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    if not args.simulate and not args.model.is_file():
        parser.error(f"Missing model: {args.model}")
    run(args)


if __name__ == "__main__":
    main()
