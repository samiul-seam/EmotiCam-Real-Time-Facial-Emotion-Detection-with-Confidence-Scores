import math
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

MODEL_PATH = 'models/face_landmarker.task'


class FaceTracker:
    def __init__(self, max_faces=5):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame):
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self.landmarker.detect(rgb)
        faces = []
        if result.face_landmarks:
            h, w, _ = frame.shape
            for landmarks in result.face_landmarks:
                xs = [lm.x for lm in landmarks]
                ys = [lm.y for lm in landmarks]
                x = int(min(xs) * w)
                y = int(min(ys) * h)
                bx = int((max(xs) - min(xs)) * w)
                by = int((max(ys) - min(ys)) * h)
                pad = int(0.15 * max(bx, by))
                x = max(0, x - pad)
                y = max(0, y - pad)
                bx = min(w - x, bx + 2 * pad)
                by = min(h - y, by + 2 * pad)
                faces.append({
                    'bbox': (x, y, bx, by),
                    'center': (x + bx // 2, y + by // 2),
                })
        return faces

    def close(self):
        self.landmarker.close()


def match_faces(current_faces, prev_faces, next_id, max_dist=100):
    used = set()
    result = []
    for cf in current_faces:
        best_dist = max_dist
        best_j = None
        for j, pf in enumerate(prev_faces):
            if j in used:
                continue
            dist = math.hypot(
                cf['center'][0] - pf['center'][0],
                cf['center'][1] - pf['center'][1],
            )
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j is not None:
            cf['id'] = prev_faces[best_j]['id']
            used.add(best_j)
        else:
            cf['id'] = next_id
            next_id += 1
        result.append(cf)
    return result, next_id
