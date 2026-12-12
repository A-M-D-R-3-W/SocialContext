import cv2
import numpy as np


def color_mask(image, mask, color, alpha=0.4):
    output = image.copy()
    output[mask] = ((1 - alpha) * image[mask] + alpha * np.array(color)).astype(np.uint8)
    return output


def gp_video_text(image, text, xy, color=(255, 255, 255), scale=0.48):
    x, y = map(int, xy)
    if y < 8 or y >= image.shape[0]:
        return
    x = max(0, min(x, image.shape[1] - 20))
    available = max(10, image.shape[1] - x - 6)
    width = cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    scale = max(0.24, min(scale, scale * available / max(1, width)))
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, tuple(map(int, color)), 1, cv2.LINE_AA)


def gp_dashed_box(image, box, color, thickness=2):
    if box is None or not np.isfinite(box).all():
        return
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
    y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                 ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        if length <= 0:
            continue
        for start in range(0, length, 14):
            p = np.rint(np.array(a) + (np.array(b) - a) * start / length).astype(int)
            q = np.rint(np.array(a) + (np.array(b) - a) * min(start + 8, length) / length).astype(int)
            cv2.line(image, tuple(p), tuple(q), color, thickness, cv2.LINE_AA)
