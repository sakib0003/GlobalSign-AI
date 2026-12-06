import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

def crop_hand_for_asl(image):
    rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    points = result.multi_hand_landmarks[0].landmark

    xs = [p.x * width for p in points]
    ys = [p.y * height for p in points]

    pad_x = (max(xs) - min(xs)) * 0.12
    pad_y = (max(ys) - min(ys)) * 0.12

    x1 = max(0, int(min(xs) - pad_x))
    x2 = min(width, int(max(xs) + pad_x))
    y1 = max(0, int(min(ys) - pad_y))
    y2 = min(height, int(max(ys) + pad_y))

    crop = rgb[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    h, w = crop.shape[:2]
    side = max(h, w)

    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    y_offset = (side - h) // 2
    x_offset = (side - w) // 2

    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = crop

    return Image.fromarray(canvas).resize((224, 224))
