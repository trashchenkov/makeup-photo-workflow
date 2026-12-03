from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import shutil
from struct import unpack_from
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageCms

from image_platform import decode_png
from портрет import normalized_jpeg
from vision_linux import model_matches, setup_models


class ModelSetupTests(unittest.TestCase):
    def test_setup_does_not_publish_a_corrupt_download(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with patch('vision_linux.model_dir', return_value=folder), \
                    patch('vision_linux.MODELS', (('model.task', sha256(b'valid').hexdigest()),)), \
                    patch('vision_linux.urlopen', return_value=BytesIO(b'corrupt')):
                with self.assertRaisesRegex(ValueError, 'Контрольная сумма'):
                    setup_models()
            self.assertEqual(list(folder.iterdir()), [])

    def test_setup_reuses_verified_local_models(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / 'model.task'
            path.write_bytes(b'valid')
            digest = sha256(b'valid').hexdigest()
            with patch('vision_linux.model_dir', return_value=folder), \
                    patch('vision_linux.MODELS', (('model.task', digest),)), \
                    patch('vision_linux.urlopen') as download:
                self.assertEqual(setup_models(), folder)
                download.assert_not_called()
            self.assertTrue(model_matches(path, digest))


@unittest.skipUnless(sys.platform == 'linux' and (shutil.which('magick') or shutil.which('convert')),
                     'Linux ImageMagick round trip')
class LinuxImageTests(unittest.TestCase):
    def test_exif_applied_once_and_export_is_full_size_srgb(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / 'исходник.jpg'
            image = Image.new('RGB', (128, 80), 'red')
            image.paste('blue', (64, 0, 128, 80))
            exif = Image.Exif()
            exif[274] = 6
            image.save(original, exif=exif)
            decode_png(original, folder / 'decoded.png')
            with Image.open(folder / 'decoded.png') as decoded:
                self.assertEqual(decoded.size, (80, 128))
                self.assertIn(decoded.getexif().get(274), (None, 1))
            final = folder / 'готовый.jpg'
            normalized_jpeg(original, final, folder)
            with Image.open(final) as export:
                self.assertEqual(export.size, (80, 128))
                self.assertGreater(export.getpixel((40, 15))[0], 230)
                self.assertGreater(export.getpixel((40, 110))[2], 230)
                profile = ImageCms.getProfileDescription(BytesIO(export.info['icc_profile']))
                self.assertIn('sRGB', profile)


    @unittest.skipUnless(find_spec('pillow_heif'), 'HEIC fixture encoder')
    def test_heic_embedded_icc_is_used_not_just_replaced(self):
        from pillow_heif import from_pillow, open_heif

        # Make a conspicuously different RGB test profile: swap the red/blue
        # primaries while leaving the white point and transfer curves unchanged.
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        profile = bytearray(srgb)
        tags = {}
        for offset in range(132, 132 + 12 * unpack_from('>I', profile, 128)[0], 12):
            tag, start, length = unpack_from('>4sII', profile, offset)
            tags[tag] = slice(start, start + length)
        red, blue = tags[b'rXYZ'], tags[b'bXYZ']
        profile[red], profile[blue] = profile[blue], profile[red]
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / 'цвет.heic'
            image = Image.new('RGB', (64, 80), (180, 97, 58))
            image.info['icc_profile'] = bytes(profile)
            from_pillow(image).save(original, quality=-1)
            input_heic = open_heif(original)
            self.assertEqual(input_heic.info['icc_profile'], bytes(profile))
            expected = ImageCms.profileToProfile(
                input_heic.to_pillow(), BytesIO(profile), BytesIO(srgb),
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            )
            self.assertGreater(expected.getpixel((32, 40))[2], 150)
            decode_png(original, folder / 'decoded.png')
            with Image.open(folder / 'decoded.png') as actual:
                self.assertEqual(actual.size, image.size)
                self.assertTrue(actual.info['icc_profile'])
                self.assertLessEqual(max(abs(a-b) for a, b in zip(
                    expected.getpixel((32, 40)), actual.convert('RGB').getpixel((32, 40))
                )), 4)
