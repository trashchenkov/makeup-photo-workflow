from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageCms

import пакет as batch


class PackagedStyleTests(unittest.TestCase):
    def test_studio_can_be_loaded_from_the_skill_directory(self):
        styles = Path(batch.__file__).resolve().parents[1] / 'assets' / 'styles'
        studio = batch.load_style(styles / 'studio.json')
        self.assertEqual(studio['lut'], styles / 'studio.hald.png')
        self.assertTrue(studio['name'].startswith('Студия'))


class BatchTests(unittest.TestCase):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

    def setUp(self):
        scope = TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        self.root = Path(scope.name)
        self.inputs = self.root/'originals'
        self.inputs.mkdir()
        self.output = self.root/'results'
        self.lut = self.root/'look.png'
        self.profile = self.root/'style.json'
        self.photo(self.inputs/'portrait.jpg')
        Image.new('RGB', (8, 8)).save(self.lut)
        self.assertEqual(self.cli('style', self.lut, self.profile, '--name', 'Studio'), 0)

    def photo(self, path, color='salmon'):
        Image.new('RGB', (96, 160), color).save(path, icc_profile=self.icc)

    def cli(self, *args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            try:
                status = batch.main([str(arg) for arg in args])
            except SystemExit as exc:
                status = exc.code
        return 0 if status is None else status

    def run_batch(self, *options, output=None, profile=None):
        return self.cli('run', self.inputs, self.output if output is None else output,
                        '--style', self.profile if profile is None else profile, *options)

    @staticmethod
    def metrics(landmarks, **overrides):
        return {
            'face_count': landmarks['face_count'], 'landmarks': landmarks,
            'mask_peak': .95, 'mask_mean': .43, 'active_fraction': .64, 'strong_fraction': .33,
            **overrides,
        }

    def sample(self, source=None, *options):
        return self.cli('sample', source or self.inputs/'portrait.jpg', self.output,
                        '--style', self.profile, *options)

    def report(self):
        return json.loads((self.output/'отчёт.json').read_text(encoding='utf-8'))

    def test_skin_report_flags_weak_masks_without_exposing_landmarks(self):
        style = {'smooth': .80, 'sheen': .76}
        normal = self.metrics({'face_count': 1})
        weak = dict(normal, mask_peak=.20)
        sparse = dict(normal, mask_mean=.02, strong_fraction=.005)
        for data, expected, warning in ((normal, 'applied', None),
                                        (weak, 'weak-mask', batch.WEAK_MASK),
                                        (sparse, 'weak-mask', batch.WEAK_MASK)):
            with self.subTest(expected=expected, parameters=data):
                metrics, reason = batch.describe_skin(data, 'texture', style, None)
                self.assertEqual((metrics['status'], reason), (expected, warning))
                self.assertEqual(metrics['mode'], 'texture')
                self.assertEqual(metrics['face_count'], 1)
                self.assertNotIn('landmarks', metrics)
        metrics, reason = batch.describe_skin(normal, 'classic', {'smooth': 0, 'sheen': 0}, None)
        self.assertEqual((metrics['status'], reason), ('disabled', None))

    def test_sample_compare_keeps_one_detection_and_separates_skin_from_color(self):
        source = self.inputs/'portrait.jpg'
        before = source.read_bytes(), self.profile.read_bytes(), self.lut.read_bytes()
        points = {'face_count': 1}
        detector = Mock(return_value=points)

        def skin(input_file, target, *_amounts, detector, person_matte, skin_mode):
            self.assertEqual(input_file, source)
            self.assertIs(detector(input_file, person_matte), points)
            target.mkdir()
            self.fake_jpeg(input_file, target/'01_исходник.jpg')
            self.photo(target/'03_выравнивание_и_сияние.jpg',
                       color='green' if skin_mode == 'classic' else 'blue')
            return self.metrics(points)

        def proof(stages, output, landmarks):
            self.assertIs(landmarks, points)
            self.assertEqual([x[0] for x in stages], [
                'Исходник', 'Кожа · classic', 'Кожа · texture', 'Цвет · classic', 'Цвет · texture',
            ])
            saved = output/'сравнение.jpg'
            self.fake_jpeg(stages[0][1], saved)
            return {'overall': saved.name}

        with (
            patch.object(batch, 'prepared_detector', return_value=nullcontext(detector)) as prepare,
            patch.object(batch, 'render_skin', side_effect=skin) as retouch,
            patch.object(batch, 'encode', side_effect=self.fake_jpeg) as encode,
            patch.object(batch, 'save_preview', side_effect=proof) as preview,
        ):
            self.assertEqual(self.sample(source, '--skin-mode', 'compare'), 0)
        prepare.assert_called_once()
        detector.assert_called_once()
        preview.assert_called_once()
        self.assertEqual([c.kwargs['skin_mode'] for c in retouch.call_args_list],
                         ['classic', 'texture'])
        self.assertEqual([c.args[0].name for c in encode.call_args_list],
                         ['03_выравнивание_и_сияние.jpg'] * 2)
        self.assertTrue(all(c.args[2:] == (self.lut.resolve(), '-hald-clut')
                            for c in encode.call_args_list))
        report = self.report()
        self.assertEqual(report['previews'], {'overall': 'сравнение.jpg'})
        self.assertEqual([x['skin']['mode'] for x in report['variants']], ['classic', 'texture'])
        self.assertTrue((self.output/report['original']).is_file())
        self.assertTrue((self.output/report['previews']['overall']).is_file())
        for variant in report['variants']:
            self.assertEqual(variant['skin']['status'], 'applied')
            self.assertNotIn('landmarks', variant['skin'])
            self.assertTrue((self.output/variant['skin_path']).is_file())
            self.assertTrue((self.output/variant['color_path']).is_file())
        self.assertEqual(before, (source.read_bytes(), self.profile.read_bytes(), self.lut.read_bytes()))

    def test_sample_compare_without_face_keeps_one_color_and_no_skin_stage(self):
        source = self.inputs/'portrait.jpg'
        points = {'face_count': 2}
        detector = Mock(return_value=points)

        def no_face(input_file, target, *_amounts, detector, person_matte, skin_mode):
            found = detector(input_file, person_matte)
            raise batch.NoUsableFace('no reliable landmarks', diagnostics={'landmarks': found, **found})

        def proof(stages, output, landmarks):
            self.assertIsNone(landmarks)
            self.assertEqual([stage[0] for stage in stages], ['Исходник', 'Цвет · без ретуши кожи'])
            saved = output/'сравнение.jpg'
            self.fake_jpeg(stages[0][1], saved)
            return {'overall': saved.name}

        with (
            patch.object(batch, 'prepared_detector', return_value=nullcontext(detector)),
            patch.object(batch, 'render_skin', side_effect=no_face),
            patch.object(batch, 'normalized_jpeg', side_effect=self.fake_jpeg),
            patch.object(batch, 'encode', side_effect=self.fake_jpeg) as encode,
            patch.object(batch, 'save_preview', side_effect=proof),
        ):
            self.assertEqual(self.sample(source, '--skin-mode', 'compare'), 0)
        detector.assert_called_once()
        encode.assert_called_once()
        classic, texture = self.report()['variants']
        self.assertEqual(classic['color_path'], texture['color_path'])
        self.assertIsNone(classic['skin_path'])
        self.assertIsNone(texture['skin_path'])
        self.assertEqual(classic['skin']['status'], 'skipped')
        self.assertEqual(texture['skin']['status'], 'skipped')
        self.assertEqual(classic['skin']['face_count'], 2)
        self.assertTrue((self.output/classic['color_path']).is_file())
        self.assertEqual(len(list((self.output/'этапы').iterdir())), 2)

    def test_sample_rejects_style_lut_and_preserves_existing_output(self):
        with patch.object(batch, 'prepared_detector') as prepare:
            self.assertEqual(self.sample(self.lut), 2)
            self.assertFalse(self.output.exists())
            self.output.mkdir()
            marker = self.output/'existing.txt'
            marker.write_text('keep', encoding='utf-8')
            self.assertEqual(self.sample(), 2)
            self.assertEqual(list(self.output.iterdir()), [marker])
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
            prepare.assert_not_called()

    def test_batch_uses_selected_texture_and_reports_weak_mask(self):
        def skin(source, output, *_amounts, **kwargs):
            output.mkdir()
            self.fake_jpeg(source, output/'03_выравнивание_и_сияние.jpg')
            return self.metrics({'face_count': 1}, mask_peak=.20)

        with (
            patch.object(batch, 'prepared_detector', return_value=nullcontext(Mock())),
            patch.object(batch, 'render_skin', side_effect=skin) as retouch,
            patch.object(batch, 'encode', side_effect=self.fake_jpeg),
            patch.object(batch, 'add_background_review'),
        ):
            self.assertEqual(self.run_batch('--skin-mode', 'texture'), 0)
        self.assertEqual(retouch.call_args.kwargs['skin_mode'], 'texture')
        report = self.report()
        self.assertEqual(report['settings']['skin_mode'], 'texture')
        self.assertEqual(report['summary'], {'ok': 0, 'review': 1, 'error': 0})
        frame, = report['frames']
        self.assertEqual(frame['skin']['mode'], 'texture')
        self.assertEqual(frame['skin']['status'], 'weak-mask')
        self.assertEqual(frame['reasons'], [batch.WEAK_MASK])
        self.assertTrue((self.output/frame['result']).is_file())

    def test_style_is_required_without_writing_results(self):
        self.assertNotEqual(self.cli('run', self.inputs, self.output), 0)
        self.assertFalse(self.output.exists())

    def test_invalid_or_missing_profile_is_rejected(self):
        missing = self.root/'missing.json'
        broken = self.root/'broken.json'
        broken.write_text('{not json}', encoding='utf-8')
        for profile in (missing, broken):
            with self.subTest(profile=profile):
                self.assertNotEqual(self.run_batch(profile=profile), 0)
                self.assertFalse(self.output.exists())

    def test_invalid_lut_and_strength_cannot_create_profiles(self):
        wrong_shape = self.root/'wrong.png'
        Image.new('RGB', (10, 10)).save(wrong_shape)
        invalid = self.root/'invalid.json'
        for lut, extra in ((wrong_shape, ()), (self.lut, ('--smooth', 'nan')),
                           (self.lut, ('--sheen', '1.1'))):
            with self.subTest(lut=lut, args=extra):
                self.assertNotEqual(self.cli('style', lut, invalid, '--name', 'Test', *extra), 0)
                self.assertFalse(invalid.exists())

    def test_saved_style_uses_relative_lut_and_detects_missing_lut(self):
        profile = json.loads(self.profile.read_text(encoding='utf-8'))
        self.assertEqual(profile['name'], 'Studio')
        self.assertEqual(Path(profile['lut']), Path('look.png'))
        self.lut.rename(self.lut.with_name('moved.png'))
        self.assertNotEqual(self.run_batch(), 0)
        self.assertFalse(self.output.exists())

    def test_cannot_overwrite_existing_style_or_output(self):
        initial = self.profile.read_bytes()
        self.assertNotEqual(self.cli('style', self.lut, self.profile, '--name', 'Other'), 0)
        self.assertEqual(self.profile.read_bytes(), initial)
        self.output.mkdir()
        marker = self.output/'draft.txt'
        marker.write_text('keep', encoding='utf-8')
        self.assertNotEqual(self.run_batch(), 0)
        self.assertEqual(list(self.output.iterdir()), [marker])
        self.assertEqual(marker.read_text(), 'keep')

    def test_nested_output_cannot_be_mixed_into_originals(self):
        nested = self.inputs/'nested'/'rendered'
        self.assertNotEqual(self.run_batch(output=nested), 0)
        self.assertFalse(nested.parent.exists())

    def test_selected_lut_inside_input_is_not_processed_as_a_photo(self):
        lut = self.inputs/'configured-table.png'
        self.lut.rename(lut)
        another_png = self.inputs/'real-photo.png'
        self.photo(another_png)
        images = batch.select_images(self.inputs, self.output, lut.resolve())
        self.assertEqual({p.name for p in images}, {'portrait.jpg', another_png.name})

    def fake_jpeg(self, source, output, *args):
        with Image.open(source) as image:
            image.convert('RGB').save(output, 'JPEG', icc_profile=self.icc)

    def test_one_style_runs_the_folder_and_isolates_unusable_frames(self):
        good = self.inputs/'second.jpeg'
        no_face = self.inputs/'without-face.jpg'
        bad = self.inputs/'bad.jpg'
        self.photo(good, 'green')
        self.photo(no_face, 'blue')
        bad.write_bytes(b'not an image')
        self.photo(self.inputs/'.hidden.jpg')
        (self.inputs/'aside.txt').write_text('ignore me', encoding='utf-8')
        (self.inputs/'archive').mkdir()
        self.photo(self.inputs/'archive'/'nested.jpg')
        (self.inputs/'alias.jpg').symlink_to(good)
        inputs_before = {p.name: p.read_bytes() for p in self.inputs.iterdir() if p.is_file()}

        def skin(source, output, *amounts, **kwargs):
            if source.name == bad.name:
                raise OSError('decode failed')
            if source.name == no_face.name:
                raise batch.NoUsableFace('no reliable landmarks')
            output.mkdir()
            self.fake_jpeg(source, output/'03_выравнивание_и_сияние.jpg')
            matte = Image.new('L', (96, 160))
            matte.paste(255, (26, 22, 79, 151))
            matte.save(kwargs['person_matte'], 'PPM')

        with (
            patch.object(batch, 'run') as run,
            patch.object(batch, 'magick_command', side_effect=lambda *args: ['imagemagick', *args]),
            patch.object(batch, 'srgb_profile'),
            patch.object(batch, 'open_detector', return_value=nullcontext(skin)) as open_detector,
            patch.object(batch, 'render_skin', side_effect=skin) as retouch,
            patch.object(batch, 'normalized_jpeg', side_effect=self.fake_jpeg) as normalize,
            patch.object(batch, 'encode', side_effect=self.fake_jpeg) as encode,
            patch.object(batch, 'magick',
                         side_effect=lambda source, *options: self.fake_jpeg(source, options[-1])),
            patch.object(batch, 'candidates', return_value=[]),
        ):
            code = self.run_batch()

        self.assertEqual(code, 1)
        run.assert_called_once_with('imagemagick', '-version', capture_output=True)
        open_detector.assert_called_once()
        self.assertTrue(all(c.kwargs['detector'] is skin for c in retouch.call_args_list))
        self.assertTrue(all(c.kwargs['skin_mode'] == 'classic' for c in retouch.call_args_list))
        self.assertEqual({c.args[0].name for c in retouch.call_args_list},
                         {'portrait.jpg', good.name, no_face.name, bad.name})
        self.assertEqual(retouch.call_count, 4)
        self.assertEqual(normalize.call_count, 1)
        self.assertEqual(normalize.call_args.args[0].resolve(), no_face.resolve())
        self.assertEqual(encode.call_count, 3)
        self.assertTrue(all((call.args[2].resolve(), call.args[3]) == (self.lut.resolve(), '-hald-clut')
                            for call in encode.call_args_list))
        report = json.loads((self.output/'отчёт.json').read_text(encoding='utf-8'))
        self.assertEqual(report['style'], 'Studio')
        self.assertEqual(report['settings']['skin_mode'], 'classic')
        self.assertEqual(report['summary'], {'ok': 2, 'review': 1, 'error': 1})
        frames = {row['input']: row for row in report['frames']}
        self.assertIsNone(frames[bad.name]['result'])
        self.assertEqual(frames[no_face.name]['status'], 'review')
        self.assertTrue(frames[no_face.name]['reasons'])
        self.assertTrue(any('Фон не проверен' in item for item in frames[no_face.name]['reasons']))
        for name in ('portrait.jpg', good.name, no_face.name):
            with Image.open(self.output/frames[name]['result']) as img:
                self.assertEqual((img.format, img.size), ('JPEG', (96, 160)))
                self.assertTrue(img.info['icc_profile'])
        self.assertEqual(inputs_before,
                         {p.name: p.read_bytes() for p in self.inputs.iterdir() if p.is_file()})


if __name__ == '__main__':
    unittest.main()
