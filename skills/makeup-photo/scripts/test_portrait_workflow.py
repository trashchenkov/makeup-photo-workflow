from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from PIL import Image, ImageCms

import портрет as workflow


class PortraitWorkflowTests(unittest.TestCase):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root/'кадр.png'
        self.output = self.root/'результат'
        self.lut = self.root/'look.png'
        self.reference = self.root/'эталон.png'
        Image.new('RGB', (96, 160), 'salmon').save(self.input)
        Image.new('RGB', (96, 160), 'green').save(self.reference)
        Image.new('RGB', (8, 8)).save(self.lut)
        self.config = self.root/'маска.json'
        self.config.write_text(json.dumps({
            'frame': self.input.stem,
            'canvas': [96, 160],
            'skin': [[45, 45, 4, 4]],
            'protect': [],
            'flyaway': [[5, 5], [5, 10]],
            'background_bottom': [75, 85],
        }), encoding='utf-8')

    def args(self, *options):
        return [str(self.input), str(self.output), *map(str, options)]

    def snapshot(self):
        return {
            p.relative_to(self.root): None if p.is_dir() else p.read_bytes()
            for p in self.root.rglob('*')
        }

    def assert_rejected(self, *options, message):
        before = self.snapshot()
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            workflow.main(self.args(*options))
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertEqual(self.snapshot(), before)

    def test_lightroom_input_does_not_receive_color_again(self):
        self.assert_rejected('--start', 'lightroom', '--lut', self.lut,
                             message='Не применяйте LUT повторно')

    def test_original_context_is_rejected_for_original_start(self):
        self.assert_rejected('--original', self.reference, message='вход уже является исходником')

    def test_lightroom_comparison_has_original_and_reference_but_no_edit(self):
        context = self.root/'исходник.png'
        Image.new('RGB', (96, 160), 'yellow').save(context)
        args = workflow.parser().parse_args(self.args('--start', 'lightroom',
                                                       '--original', context,
                                                       '--reference', self.reference))
        with patch.object(workflow, 'render_skin') as skin, \
             patch.object(workflow, 'render_local') as finish, \
             patch.object(workflow, 'normalized_jpeg',
                          side_effect=lambda src, dest, tmp: self.fake_jpeg(src, dest)) as normalize, \
             patch.object(workflow, 'run', side_effect=self.fake_montage), \
             patch.object(workflow, 'encode', side_effect=self.fake_jpeg):
            _, report = workflow.assemble(args, workflow.validate(args), self.root)
        self.assertEqual([step['role'] for step in report['steps']],
                         ['context', 'input', 'reference'])
        self.assertEqual(report['result'], '01_вход_Lightroom.jpg')
        self.assertEqual([c.args[0] for c in normalize.call_args_list],
                         [context, self.input, self.reference])
        skin.assert_not_called()
        finish.assert_not_called()

    def test_finish_requires_post_color_pixels(self):
        for start in ('original', 'skin'):
            with self.subTest(start=start):
                self.assert_rejected('--start', start, '--finish-kind', 'local',
                                     '--finish-config', self.config,
                                     message='Для финиша нужен явный LUT')

    def test_finish_arguments_must_be_paired(self):
        for options in (('--finish-kind', 'local'), ('--finish-config', self.config)):
            with self.subTest(options=options):
                self.assert_rejected('--start', 'lightroom', *options,
                                     message='задаются вместе')

    def test_cannot_use_a_different_frames_finish_mask(self):
        config = json.loads(self.config.read_text())
        self.config.write_text(json.dumps({**config, 'frame': 'другой_кадр'}))
        self.assert_rejected('--start', 'lightroom', '--finish-kind', 'local',
                             '--finish-config', self.config,
                             message='не соответствует входному кадру')

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        (self.output/'сохранить.txt').write_text('Существующий результат', encoding='utf-8')
        self.assert_rejected('--start', 'lightroom', message='уже существует')

    def test_invalid_skin_strengths_are_rejected(self):
        for name, value in (('--smooth', '-0.1'), ('--sheen', '1.1'), ('--sheen', 'nan')):
            with self.subTest(name=name, value=value):
                self.assert_rejected(name, value, message=f'{name}: число')

    def test_failed_assembly_is_not_published(self):
        def fail(args, config, temporary):
            partial = temporary/'result'
            partial.mkdir()
            (partial/'partial.jpg').write_text('incomplete')
            raise OSError('сбой сборки')

        with patch.object(workflow, 'assemble', side_effect=fail):
            self.assert_rejected('--start', 'lightroom', message='сбой сборки')

    def fake_jpeg(self, source, output):
        with Image.open(source) as image:
            image.convert('RGB').save(output, 'JPEG', icc_profile=self.profile)

    def fake_skin(self, source, directory, *amounts):
        directory.mkdir()
        self.fake_jpeg(source, directory/'01_исходник.jpg')
        self.fake_jpeg(source, directory/'03_выравнивание_и_сияние.jpg')

    def fake_montage(self, *cmd):
        if Path(cmd[0]).name == 'magick':
            self.assertEqual(cmd[1], 'montage')
        else:
            self.assertEqual(Path(cmd[0]).name, 'montage')
        self.assertIn('-tile', cmd)
        self.fake_jpeg(self.input, cmd[-1])

    def test_color_without_explicit_lut_is_skipped_and_reference_stays_separate(self):
        args = workflow.parser().parse_args(self.args('--reference', self.reference))
        config = workflow.validate(args)
        with patch.object(workflow, 'render_skin', side_effect=self.fake_skin) as skin, \
             patch.object(workflow, 'normalized_jpeg',
                          side_effect=lambda src, dest, tmp: self.fake_jpeg(src, dest)) as normalize, \
             patch.object(workflow, 'run', side_effect=self.fake_montage), \
             patch.object(workflow, 'encode', side_effect=shutil.copyfile) as encode:
            directory = self.root/'work'
            directory.mkdir()
            bundle, report = workflow.assemble(args, config, directory)
        self.assertEqual(skin.call_args.args[0], self.input)
        self.assertEqual(normalize.call_count, 1)
        self.assertEqual(normalize.call_args.args[0], self.reference)
        self.assertEqual(encode.call_count, 1)  # Comparison sheet export only.
        self.assertIsNone(report['lut'])
        self.assertEqual(report['result'], '02_наша_кожа.jpg')
        self.assertEqual(report['reference'], str(self.reference.resolve()))
        self.assertEqual(report['steps'][-1]['role'], 'reference')
        self.assertTrue((bundle/'05_эталон.jpg').is_file())
        self.assertFalse(self.output.exists())  # Staging is distinct from publishing.

    def test_pipeline_finishes_the_color_stage_not_the_reference(self):
        selection = json.loads(self.config.read_text())
        self.config.write_text(json.dumps({
            **selection, 'frame': '03_наш_цвет', 'source_frame': self.input.stem,
        }))
        args = workflow.parser().parse_args(self.args(
            '--start', 'skin', '--lut', self.lut, '--finish-kind', 'local',
            '--finish-config', self.config, '--reference', self.reference,
        ))
        config = workflow.validate(args)
        directory = self.root/'work'
        directory.mkdir()

        def fake_finish(source, selection, stage):
            stage.mkdir()
            self.fake_jpeg(source, stage/'03_наш_финиш.jpg')

        with patch.object(workflow, 'render_skin') as skin, \
             patch.object(workflow, 'render_local', side_effect=fake_finish) as finish, \
             patch.object(workflow, 'normalized_jpeg',
                          side_effect=lambda src, dest, tmp: self.fake_jpeg(src, dest)) as normalize, \
             patch.object(workflow, 'run', side_effect=self.fake_montage), \
             patch.object(workflow, 'encode',
                          side_effect=lambda src, dest, *ops: shutil.copyfile(src, dest)) as encode:
            bundle, report = workflow.assemble(args, config, directory)
        skin.assert_not_called()
        normalize.assert_has_calls([
            call(self.input, bundle/'01_вход_после_кожи.jpg', directory),
            call(self.reference, bundle/'05_эталон.jpg', directory),
        ])
        self.assertEqual(encode.call_args_list[0].args,
                         (bundle/'01_вход_после_кожи.jpg', bundle/'03_наш_цвет.jpg',
                          self.lut, '-hald-clut'))
        self.assertEqual(finish.call_args.args[:2], (bundle/'03_наш_цвет.jpg', config))
        self.assertEqual(report['result'], '04_наш_финиш.jpg')
        self.assertEqual(report['steps'][-1]['role'], 'reference')


if __name__ == '__main__':
    unittest.main()
