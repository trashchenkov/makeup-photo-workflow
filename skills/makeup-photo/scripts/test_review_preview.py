import hashlib
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageChops, ImageCms

from review_preview import GAP, HEADER, detail_boxes, save_preview


class ReviewPreviewTests(unittest.TestCase):
    LANDMARKS = {
        'face_count': 1,
        'contour': [[.17, .34], [.3, .67], [.47, .75], [.66, .62], [.77, .34]],
        'left_eye': [[.26, .30], [.34, .33]],
        'right_eye': [[.57, .30], [.68, .33]],
        'left_brow': [[.23, .25], [.34, .27]],
        'right_brow': [[.56, .26], [.69, .24]],
        'nose': [[.42, .42], [.49, .44]],
        'lips': [[.37, .53], [.5, .55], [.55, .53]],
    }

    def test_five_stages_row_keeps_native_decoded_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stages = []
            hashes = []
            size = (600, 780)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            gradient = Image.linear_gradient('L').resize(size)
            for i, label in enumerate(('Исходник', 'Кожа A', 'Цвет A', 'Кожа B', 'Цвет B')):
                path = folder / f'stage-{i}.jpg'
                Image.merge('RGB', (gradient, Image.new('L', size, i * 45), gradient)).save(
                    path, quality=98, icc_profile=profile)
                stages.append((label, path))
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())

            files = save_preview(stages, folder, self.LANDMARKS)
            self.assertEqual(set(files), {'overall', 'cheek', 'eyelid', 'lips'})
            with Image.open(folder / files['overall']) as overall:
                self.assertEqual(overall.info['icc_profile'], profile)
                self.assertLess(overall.height, size[1])

            for key, box in detail_boxes(self.LANDMARKS, size).items():
                w, h = box[2] - box[0], box[3] - box[1]
                with Image.open(folder / files[key]) as sheet:
                    self.assertEqual(sheet.format, 'PNG')
                    self.assertEqual(sheet.info['icc_profile'], profile)
                    column = (sheet.width - GAP) // len(stages) - GAP
                    for i, (_, path) in enumerate(stages):
                        x = GAP + i * (column + GAP) + column // 2 - w // 2
                        tile = sheet.crop((x, HEADER, x + w, HEADER + h))
                        with Image.open(path) as source:
                            self.assertIsNone(ImageChops.difference(tile, source.crop(box)).getbbox())
            self.assertEqual(hashes, [hashlib.sha256(path.read_bytes()).hexdigest()
                                      for _, path in stages])

    def test_without_confident_landmarks_only_overall_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'source.jpg'
            Image.new('RGB', (32, 44)).save(source)
            files = save_preview([('Исходник', source)], folder, {'face_count': 2})
            self.assertEqual(list(files), ['overall'])
            with Image.open(folder / files['overall']) as overall:
                self.assertTrue(overall.info['icc_profile'])
            with self.assertRaises(FileExistsError):
                save_preview([('Исходник', source)], folder)

    def test_untrusted_coordinates_do_not_produce_a_detail_crop(self):
        landmarks = {**self.LANDMARKS, 'lips': [[.3, .4], [.5, float('nan')]]}
        self.assertEqual(detail_boxes(landmarks, (600, 780)), {})
        landmarks = {name: [[x * .5, y * .5] for x, y in points]
                     for name, points in self.LANDMARKS.items() if name != 'face_count'}
        boxes = detail_boxes({**landmarks, 'face_count': 1}, (230, 230))
        self.assertIn('eyelid', boxes)
        for l, t, r, b in boxes.values():
            self.assertTrue(0 <= l < r <= 230 and 0 <= t < b <= 230)

    def test_misaligned_stages_are_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b = folder / 'a.jpg', folder / 'b.jpg'
            Image.new('RGB', (64, 96)).save(a)
            Image.new('RGB', (60, 96)).save(b)
            with self.assertRaisesRegex(ValueError, 'размера'):
                save_preview([('Исходник', a), ('Кожа', b)], folder, self.LANDMARKS)
            self.assertEqual(sorted(folder.iterdir()), [a, b])

            exif = Image.Exif()
            exif[274] = 6
            Image.new('RGB', (64, 96)).save(b, exif=exif)
            with self.assertRaisesRegex(ValueError, 'ориентации'):
                save_preview([('Исходник', a), ('Кожа', b)], folder, self.LANDMARKS)


if __name__ == '__main__':
    unittest.main()
