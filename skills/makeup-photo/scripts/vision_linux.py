"""Local CPU detector for still photos; returns the Vision landmarks/matte format."""

import argparse
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


# Versioned model assets published in Google's MediaPipe solution guides.
MODEL_BASE = 'https://storage.googleapis.com/mediapipe-models/'
MODELS = (
    ('face_landmarker/face_landmarker/float16/1/face_landmarker.task',
     '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    ('hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
     'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
    ('image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite',
     '191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b'),
)

# Ordered polygons from MediaPipe's face mesh topology. Use the lower arc,
# not the full oval: the common retoucher constructs its own forehead zone.
FACE_REGIONS = {
    'contour': (234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
                377, 400, 378, 379, 365, 397, 288, 361, 323, 454),
    'left_eye': (33, 7, 163, 144, 145, 153, 154, 155, 133,
                 173, 157, 158, 159, 160, 161, 246),
    'right_eye': (263, 249, 390, 373, 374, 380, 381, 382, 362,
                  398, 384, 385, 386, 387, 388, 466),
    'left_brow': (46, 53, 52, 65, 55, 107, 66, 105, 63, 70),
    'right_brow': (276, 283, 282, 295, 285, 336, 296, 334, 293, 300),
    'nose': (168, 45, 220, 115, 48, 64, 98, 97, 2, 326, 327,
             294, 278, 344, 440, 275),
    'lips': (61, 40, 37, 0, 267, 270, 409, 291, 375, 321, 405, 314,
             17, 84, 181, 91, 146),
}
# Span the gaps between finger joints and across the palm so makeup masks
# don't accidentally smooth parts of a hand resting against the face.
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (0, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (0, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def model_dir():
    configured = os.environ.get('MAKEUP_MODELS_DIR')
    if configured:
        return Path(configured).expanduser()
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache').expanduser()
    return cache / 'makeup-photo' / 'models'


def model_matches(path, checksum):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum


def setup_models():
    directory = model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    for asset, checksum in MODELS:
        path = directory / Path(asset).name
        if model_matches(path, checksum):
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            download = Path(temporary.name)
            try:
                with urlopen(MODEL_BASE + asset, timeout=60) as response:
                    model = response.read(16 * 1024 * 1024)
                if hashlib.sha256(model).hexdigest() != checksum:
                    raise ValueError(f'Контрольная сумма модели не совпала: {path.name}')
                temporary.write(model)
                temporary.flush()
                download.replace(path)
            finally:
                download.unlink(missing_ok=True)
    return directory


def face_regions(landmarks):
    regions = {}
    for name, indices in FACE_REGIONS.items():
        points = [[landmarks[i].x, landmarks[i].y] for i in indices]
        # A partly clipped feature is not safe to retouch.
        if not all(0 <= c <= 1 for point in points for c in point):
            return {}
        regions[name] = points
    return regions


def hand_points(landmarks):
    points = [(p.x, p.y) for p in landmarks]
    if len(points) != 21 or not all(math.isfinite(c) for p in points for c in p):
        return []
    for i, j in HAND_EDGES:
        x, y = points[i]
        u, v = points[j]
        for k in (1/3, 2/3):
            points.append((x + k * (u - x), y + k * (v - y)))
    return [(x, y) for x, y in points if 0 <= x <= 1 and 0 <= y <= 1]


class LinuxVision:
    def __init__(self):
        paths = [model_dir() / Path(asset).name for asset, _ in MODELS]
        for path, (_, checksum) in zip(paths, MODELS):
            if not model_matches(path, checksum):
                raise ValueError(
                    f'Модель не установлена или повреждена: {path}. '
                    'Выполните python3 scripts/vision_linux.py setup.'
                )
        try:
            import mediapipe as mp
        except (ImportError, OSError) as exc:
            raise ValueError(
                'MediaPipe не запустился. Установите пакеты для Linux из references/install.md '
                f'и scripts/requirements-linux.txt: {exc}'
            ) from exc
        self.mp = mp
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions

        def cpu(path):
            return base(model_asset_path=str(path), delegate=base.Delegate.CPU)

        try:
            with ExitStack() as stack:
                self.face = stack.enter_context(vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=cpu(paths[0]), num_faces=2, min_face_presence_confidence=.55
                    )
                ))
                self.hands = stack.enter_context(vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=cpu(paths[1]), num_hands=2,
                        min_hand_detection_confidence=.40, min_hand_presence_confidence=.45
                    )
                ))
                self.person = stack.enter_context(vision.ImageSegmenter.create_from_options(
                    vision.ImageSegmenterOptions(
                        base_options=cpu(paths[2]), output_confidence_masks=True
                    )
                ))
                self._resources = stack.pop_all()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f'Не удалось запустить модели MediaPipe: {exc}') from exc

    def close(self):
        self._resources.close()

    def __call__(self, thumbnail, matte):
        import numpy as np
        from PIL import Image

        with Image.open(thumbnail) as source:
            pixels = np.array(source.convert('RGB'))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=pixels)
        try:
            faces = self.face.detect(image).face_landmarks
            result = {'face_count': len(faces), 'hand_points': []}
            if len(faces) == 1 and len(faces[0]) >= 468:
                result.update(face_regions(faces[0]))
                if 'contour' in result:
                    result['hand_points'] = [
                        point for hand in self.hands.detect(image).hand_landmarks
                        for point in hand_points(hand)
                    ]
        except RuntimeError as exc:
            raise ValueError(f'MediaPipe не смог распознать лицо или руки: {exc}') from exc

        # The pinned Selfie Segmenter model outputs a single person confidence
        # channel. Leave the matte absent if unusable; the batch reports that.
        try:
            masks = self.person.segment(image).confidence_masks
        except (RuntimeError, ValueError):
            return result
        if masks is not None and len(masks) == 1:
            confidence = masks[0].numpy_view()
            if confidence.ndim == 3 and confidence.shape[2] == 1:
                confidence = confidence[..., 0]
            if confidence.shape == pixels.shape[:2] and np.isfinite(confidence).all():
                mask = np.rint(np.clip(confidence, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(mask).save(matte, format='PPM')
        return result


def main():
    parser = argparse.ArgumentParser(description='Установить модели ретуши для Linux.')
    parser.add_argument('action', choices=['setup'])
    parser.parse_args()
    try:
        directory = setup_models()
    except (OSError, ValueError) as exc:
        print(f'Не удалось установить модели: {exc}', file=sys.stderr)
        return 1
    print(f'Модели готовы: {directory}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
