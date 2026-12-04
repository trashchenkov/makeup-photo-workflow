"""Labelled stage proofs and synchronized detail crops for local review."""

from math import dist, isfinite
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from image_platform import srgb_profile

PROOFS = {
    'overall': ('01_общий_вид.jpg', 'Общий вид'),
    'cheek': ('02_щека_100.png', 'Щека · 100%'),
    'eyelid': ('03_веко_100.png', 'Веко · 100%'),
    'lips': ('04_губы_100.png', 'Губы · 100%'),
}
BACKGROUND = (31, 31, 31)
TEXT = (247, 247, 247)
GAP = 12
HEADER = 34
CAPTION = 36


def _font():
    for path in (
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        'DejaVuSans.ttf',
    ):
        try:
            return ImageFont.truetype(path, size=17)
        except OSError:
            continue
    raise OSError('Для подписей нужен шрифт Arial (macOS) или DejaVu Sans (Linux).')


def _landmark_points(landmarks, name, size):
    raw = landmarks.get(name)
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise ValueError('Not enough points.')
    points = []
    for x, y in raw:
        if not (isfinite(x) and 0 <= x <= 1 and isfinite(y) and 0 <= y <= 1):
            raise ValueError('Point is outside the source image.')
        points.append((x * size[0], y * size[1]))
    return points


def _mean(points):
    return tuple(sum(coords) / len(points) for coords in zip(*points))


def _box(center, size, width, height):
    width = min(size[0], min(480, max(96, round(width))))
    height = min(size[1], min(420, max(72, round(height))))
    x = max(0, min(size[0] - width, round(center[0] - width / 2)))
    y = max(0, min(size[1] - height, round(center[1] - height / 2)))
    return x, y, x + width, y + height


def detail_boxes(landmarks, size):
    """Return shared source-pixel rectangles, or no details if detection is unusable."""
    if not isinstance(landmarks, dict) or landmarks.get('face_count') != 1:
        return {}
    try:
        contour = _landmark_points(landmarks, 'contour', size)
        eyes = [_mean(_landmark_points(landmarks, f'{side}_eye', size))
                for side in ('left', 'right')]
        brows = [_mean(_landmark_points(landmarks, f'{side}_brow', size))
                 for side in ('left', 'right')]
        nose = _mean(_landmark_points(landmarks, 'nose', size))
        lips = _mean(_landmark_points(landmarks, 'lips', size))
    except (TypeError, ValueError, OverflowError):
        return {}
    span = dist(contour[0], contour[-1])
    eye_spacing = dist(*eyes)
    if span < 20 or eye_spacing < 8:
        return {}

    across = tuple((right - left) / eye_spacing for left, right in zip(*eyes))
    down = (-across[1], across[0])
    mid = _mean(eyes)
    if sum((lip - m) * d for lip, m, d in zip(lips, mid, down)) < 0:
        down = (-down[0], -down[1])
    # In a three-quarter pose choose the eye farther from the nose along
    # the eye axis; this approximates the more visible side of the face.
    visible = max(range(2), key=lambda i:
                  abs(sum((p - n) * a for p, n, a in zip(eyes[i], nose, across))))
    cheek = tuple(e + .34 * (e - m) + .27 * span * d
                  for e, m, d in zip(eyes[visible], mid, down))
    eyelid = tuple(e + .30 * (b - e) for e, b in zip(eyes[visible], brows[visible]))
    return {
        'cheek': _box(cheek, size, .35 * span, .33 * span),
        'eyelid': _box(eyelid, size, .42 * span, .29 * span),
        'lips': _box(lips, size, .45 * span, .28 * span),
    }


def save_preview(stages, output_dir, landmarks=None):
    """Save the proof set and return a map of proof kinds to relative filenames.

    Stage files must already be oriented and normalized to sRGB. Only the
    overall proof is resampled; detail files contain unscaled RGB crops in PNG.
    """
    stages = list(stages)
    output_dir = Path(output_dir)
    if not stages or not output_dir.is_dir():
        raise ValueError('Нужны этапы и существующая папка для превью.')

    size, profile = None, None
    for _, path in stages:
        with Image.open(path) as image:
            if size is None:
                size = image.size
                profile = image.info.get('icc_profile')
            if image.size != size or image.getexif().get(274, 1) != 1:
                raise ValueError('Для сравнения нужны этапы одного размера и ориентации.')
    profile = profile or Path(srgb_profile()).read_bytes()

    boxes = detail_boxes(landmarks, size)
    proofs = {'overall': None, **boxes}
    files = {key: PROOFS[key][0] for key in proofs}
    for name in files.values():
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    font = _font()
    label_width = max(round(font.getlength(label)) + 2 * GAP for label, _ in stages)
    ratio = min(1., 360 / size[0], 540 / size[1])
    thumb_size = tuple(max(1, round(d * ratio)) for d in size)
    sheets = {}
    for key, box in proofs.items():
        width, height = (box[2] - box[0], box[3] - box[1]) if box else thumb_size
        column = max(width, label_width)
        sheet = Image.new('RGB', (len(stages) * (column + GAP) + GAP, HEADER + height + CAPTION),
                          BACKGROUND)
        draw = ImageDraw.Draw(sheet)
        draw.text((sheet.width // 2, HEADER // 2), PROOFS[key][1],
                  fill=TEXT, font=font, anchor='mm')
        sheets[key] = sheet, draw, column

    for i, (label, path) in enumerate(stages):
        # Decode each full-resolution stage once, not all stages simultaneously.
        with Image.open(path) as image:
            source = image if image.mode == 'RGB' else image.convert('RGB')
            for key, box in proofs.items():
                tile = (source.crop(box) if box else
                        source.resize(thumb_size, Image.Resampling.LANCZOS))
                sheet, draw, column = sheets[key]
                center = GAP + i * (column + GAP) + column // 2
                sheet.paste(tile, (center - tile.width // 2, HEADER))
                draw.text((center, HEADER + tile.height + CAPTION // 2), label,
                          fill=TEXT, font=font, anchor='mm')

    for key, name in files.items():
        sheet, _, _ = sheets[key]
        with (output_dir / name).open('xb') as stream:
            if key == 'overall':
                sheet.save(stream, 'JPEG', quality=95, subsampling=0, icc_profile=profile)
            else:
                sheet.save(stream, 'PNG', icc_profile=profile)
    return files
