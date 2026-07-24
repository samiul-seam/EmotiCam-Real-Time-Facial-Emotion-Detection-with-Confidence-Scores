import cv2
import numpy as np

SIDEBAR_WIDTH = 220

FACE_COLORS = [
    (0, 255, 0),
    (0, 180, 255),
    (255, 0, 0),
    (255, 0, 255),
    (0, 255, 255),
]

FONT = cv2.FONT_HERSHEY_DUPLEX


def draw_overlay(frame, faces_data):
    h, w, _ = frame.shape
    output = frame.copy()

    for i, face in enumerate(faces_data):
        x, y, bx, by = face['bbox']
        color = FACE_COLORS[i % len(FACE_COLORS)]
        cv2.rectangle(output, (x, y), (x + bx, y + by), color, 2)

        emotions = face.get('emotions', {})
        if emotions:
            top_emo, top_val = max(emotions.items(), key=lambda kv: kv[1])
            if top_val > 1.0:
                label = f"{top_emo.title()}: {top_val:.0f}%"
                (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
                label_y = max(y - 8, th + 8)
                cv2.rectangle(
                    output,
                    (x, label_y - th - 6),
                    (x + tw + 10, label_y + 4),
                    (0, 0, 0),
                    -1,
                )
                cv2.putText(
                    output, label, (x + 5, label_y - 2),
                    FONT, 0.5, color, 1, cv2.LINE_AA,
                )

    sx = w - SIDEBAR_WIDTH
    sidebar = output[:, sx:].copy()
    cv2.rectangle(sidebar, (0, 0), (SIDEBAR_WIDTH, h), (30, 30, 30), -1)
    output[:, sx:] = cv2.addWeighted(output[:, sx:], 0.55, sidebar, 0.45, 0)
    cv2.line(output, (sx, 0), (sx, h), (60, 60, 60), 1)

    y = 35
    cv2.putText(output, "EMOTION ANALYSIS", (sx + 15, y), FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    y += 20
    cv2.line(output, (sx + 10, y), (w - 10, y), (80, 80, 80), 1)
    y += 20

    if not faces_data:
        cv2.putText(output, "No face detected", (sx + 15, y + 15), FONT, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
        return output

    for i, face in enumerate(faces_data):
        y += 22
        color = FACE_COLORS[i % len(FACE_COLORS)]
        cv2.putText(output, f"Face #{i+1}", (sx + 15, y), FONT, 0.5, color, 1, cv2.LINE_AA)
        y += 14

        emotions = face.get('emotions', {})
        if emotions:
            sorted_emos = sorted(emotions.items(), key=lambda kv: -kv[1])
            for emo, val in sorted_emos:
                if val > 1.0:
                    text = f"{emo.title()}: {val:.0f}%"
                    bar_w = max(int(val * 1.8), 4)
                    cv2.putText(output, text, (sx + 20, y + 15), FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
                    cv2.rectangle(output, (sx + 20, y + 20), (sx + 20 + bar_w, y + 25), color, -1)
                    y += 24

    return output
