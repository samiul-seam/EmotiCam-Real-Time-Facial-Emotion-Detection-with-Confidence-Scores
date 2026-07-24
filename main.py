import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '2'

import cv2
import time
from face_tracker import FaceTracker, match_faces
from emotion_model import EmotionModel, EMOTIONS
from overlay import draw_overlay

EMOTION_EVERY = 3


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = FaceTracker(max_faces=5)
    model = EmotionModel()
    print(f"Using emotion backend: {model.backend}")

    prev_faces = []
    next_id = 0
    frame_count = 0

    print("EmotiCam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from webcam")
            break

        start = time.perf_counter()

        raw_faces = tracker.detect(frame)
        matched_faces, next_id = match_faces(raw_faces, prev_faces, next_id, max_dist=100)
        active_ids = set(f['id'] for f in matched_faces)

        if frame_count % EMOTION_EVERY == 0:
            for face in matched_faces:
                x, y, bx, by = face['bbox']
                roi = frame[y:y + by, x:x + bx]
                face['emotions'] = model.update(face['id'], roi)
        else:
            for face in matched_faces:
                face['emotions'] = model.current(face['id'])

        model.cleanup(active_ids)

        output = draw_overlay(frame, matched_faces)

        fps = 1.0 / (time.perf_counter() - start)
        cv2.putText(
            output, f"FPS: {fps:.1f}", (10, 30),
            cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA,
        )
        cv2.putText(
            output, f"Faces: {len(matched_faces)}", (10, 55),
            cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
        )

        cv2.imshow('EmotiCam', output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        prev_faces = matched_faces
        frame_count += 1

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
