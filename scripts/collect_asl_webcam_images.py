import cv2
from pathlib import Path
import argparse
import time

ROOT = Path("datasets/processed/asl_webcam_adaptation")

parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True, help="ASL label: A-Z, del, nothing, space")
parser.add_argument("--samples", type=int, default=100)
args = parser.parse_args()

label = args.label
if label not in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["del", "nothing", "space"]:
    raise ValueError("Invalid ASL label")

output_dir = ROOT / label
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam not available")

saved = 0
print("Show the sign clearly.")
print("SPACE = capture image | Q = quit")

try:
    while saved < args.samples:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        cv2.putText(
            display,
            f"ASL: {label} | Saved: {saved}/{args.samples}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "SPACE: Save | Q: Quit",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.imshow("ASL Webcam Image Collector", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == 32:
            filename = output_dir / f"{label}_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1
            print(f"Saved {saved}/{args.samples}")

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"Finished: {saved} images saved in {output_dir}")