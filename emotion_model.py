import numpy as np
from collections import deque

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


class EmotionModel:
    def __init__(self):
        self.buffers = {}
        self._load_backend()

    def _load_backend(self):
        from deepface import DeepFace
        self._analyze = DeepFace.analyze
        self.backend = 'deepface'

    def predict_raw(self, face_roi):
        if face_roi.size == 0:
            return {e: 0.0 for e in EMOTIONS}
        h, w = face_roi.shape[:2]
        if h < 10 or w < 10:
            return {e: 0.0 for e in EMOTIONS}
        try:
            result = self._analyze(
                img_path=face_roi, actions=['emotion'],
                enforce_detection=False, silent=True,
            )
            emos = result[0]['emotion']
            return {k.lower(): float(v) for k, v in emos.items()}
        except Exception:
            return {e: 0.0 for e in EMOTIONS}

    def update(self, face_id, face_roi, window=5):
        raw = self.predict_raw(face_roi)
        if face_id not in self.buffers:
            self.buffers[face_id] = deque(maxlen=window)
        self.buffers[face_id].append(raw)
        return self.current(face_id)

    def current(self, face_id):
        buf = self.buffers.get(face_id)
        if not buf:
            return {e: 0.0 for e in EMOTIONS}
        avg = {}
        for emo in EMOTIONS:
            avg[emo] = float(np.mean([b[emo] for b in buf]))
        return avg

    def cleanup(self, active_ids):
        stale = set(self.buffers.keys()) - active_ids
        for sid in stale:
            del self.buffers[sid]
