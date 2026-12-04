#!/usr/bin/env python3
"""Пакетная ретушь кожи и цвет по одному выбранному стилю съёмки."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unicodedata

from PIL import Image

from image_platform import magick_command, srgb_profile
from vision_backend import open_detector
from обработать import candidates, encode, magick, preview, rgb, run
from портрет import SUPPORTS, normalized_jpeg
from ретушь_v2 import SKIN_MODES, NoUsableFace, render as render_skin
from review_preview import save_preview


FRAME_ERRORS = (OSError, ValueError, subprocess.CalledProcessError)
WEAK_MASK = 'Маска кожи слабая: эффект может быть почти незаметен. Проверьте кадр при 100%.'


def validate_lut(path):
    if not path.is_file():
        raise ValueError(f'Не найден LUT: {path}')
    with Image.open(path) as image:
        width, height = image.size
        level = round(width ** (1 / 3))
        if image.format != 'PNG' or width != height or level < 2 or level**3 != width:
            raise ValueError('Нужен квадратный Hald CLUT PNG со стороной — кубом уровня.')
        image.load()
    return path.resolve()


def validate_amount(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'{field}: укажите число от 0 до 1.')
    return value


def validate_name(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Укажите непустое имя стиля.')
    return name.strip()


def write_style(lut, profile, *, name, smooth=.80, sheen=.76):
    if profile.exists() or profile.is_symlink():
        raise ValueError(f'Профиль уже существует: {profile}')
    name = validate_name(name)
    smooth, sheen = validate_amount(smooth, 'smooth'), validate_amount(sheen, 'sheen')
    lut = validate_lut(lut)
    profile.parent.mkdir(parents=True, exist_ok=True)
    data = {
        'name': name,
        'lut': os.path.relpath(lut, profile.parent.resolve()),
        'smooth': smooth,
        'sheen': sheen,
    }
    with profile.open('x', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write('\n')
    return data


def load_style(path):
    if not path.is_file():
        raise ValueError(f'Не найден профиль стиля: {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Профиль стиля должен быть объектом JSON.')
    lut = data.get('lut')
    if not isinstance(lut, str) or not lut.strip():
        raise ValueError('В профиле стиля не указан LUT.')
    return {
        'name': validate_name(data.get('name')),
        'lut': validate_lut(path.resolve().parent / lut),
        'smooth': validate_amount(data.get('smooth'), 'smooth'),
        'sheen': validate_amount(data.get('sheen'), 'sheen'),
    }


def select_images(input_dir, output_dir, lut):
    if not input_dir.is_dir():
        raise ValueError(f'Не найдена папка исходников: {input_dir}')
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f'Папка результата уже существует: {output_dir}')
    source_root = input_dir.resolve()
    target = output_dir.resolve()
    if target == source_root or source_root in target.parents:
        raise ValueError('Новая папка результата должна находиться вне папки исходников.')
    inputs = sorted(
        (p for p in input_dir.absolute().iterdir()
         if not p.name.startswith('.') and p.suffix.lower() in SUPPORTS
         and not p.is_symlink() and p.is_file() and p.resolve() != lut),
        key=lambda p: p.name,
    )
    if not inputs:
        raise ValueError('Во входной папке нет поддерживаемых фотографий.')
    seen = set()
    for path in inputs:
        folded = unicodedata.normalize('NFC', path.name).casefold()
        if folded in seen:
            raise ValueError(f'Имена фотографий конфликтуют при записи: {path.name}')
        seen.add(folded)
    return inputs


def error_detail(exc):
    if isinstance(exc, subprocess.CalledProcessError):
        detail = exc.stderr
        if isinstance(detail, bytes):
            detail = detail.decode('utf-8', errors='replace')
        lines = str(detail or '').strip().splitlines()
        if lines:
            return lines[0]
        return f'Команда {Path(str(exc.cmd[0])).name} завершилась с кодом {exc.returncode}.'
    return str(exc)


def add_background_review(staged_jpeg, matte, work, output_dir, result_name, frame):
    if not matte.is_file():
        frame['reasons'].append('Фон не проверен: нет маски человека.')
        return
    try:
        with Image.open(matte) as image:
            foreground = image.convert('L')
        histogram = foreground.histogram()
        coverage = sum(histogram[24:]) / sum(histogram)
        if not 0 < coverage <= .98:
            frame['reasons'].append('Фон не проверен: маска человека непригодна.')
            return
        thumb = work / 'фон.jpg'
        magick(staged_jpeg, '-resize', '1600x1600>', thumb)
        points = candidates(rgb(thumb), foreground)
        if not points:
            return
        annotated = work / 'проверить.jpg'
        preview(thumb, annotated, points)
        relative = Path('проверить') / result_name
        (output_dir / relative.parent).mkdir(exist_ok=True)
        shutil.copyfile(annotated, output_dir / relative)
        frame['preview'] = relative.as_posix()
        frame['reasons'].append(f'На тёмном фоне отмечено кандидатов: {len(points)}. Они не удалены.')
    except FRAME_ERRORS as exc:
        frame['reasons'].append(f'Не удалось проверить фон: {error_detail(exc)}')


def describe_skin(details, mode, style, reason):
    details = details or {}
    status = 'applied' if details else 'unknown'
    if reason:
        status = 'skipped'
    elif not (style['smooth'] or style['sheen']):
        status = 'disabled'
    elif details and (details['mask_peak'] < .25 or (
            details['mask_mean'] < .03 and details['strong_fraction'] < .01)):
        status = 'weak-mask'
        reason = WEAK_MASK
    keys = ('face_count', 'mask_peak', 'mask_mean', 'active_fraction', 'strong_fraction')
    return {
        'mode': mode,
        'status': status,
        **{key: details.get(key) for key in keys},
    }, reason


def render_stages(source, style, detector, work, skin_mode):
    matte = work / 'person.pgm'
    skin_dir = work / 'skin'
    try:
        details = render_skin(source, skin_dir, style['smooth'], style['sheen'],
                              detector=detector, person_matte=matte, skin_mode=skin_mode)
        original = skin_dir / '01_исходник.jpg'
        skin = skin_dir / '03_выравнивание_и_сияние.jpg'
        skin_report, reason = describe_skin(details, skin_mode, style, None)
    except NoUsableFace as exc:
        details = getattr(exc, 'diagnostics', None)
        skin_report, reason = describe_skin(details, skin_mode, style, str(exc))
        original = work / 'normalized.jpg'
        normalized_jpeg(source, original, work)
        skin = None
    return original, skin, matte, (details or {}).get('landmarks'), skin_report, reason


def apply_color(source, target, lut):
    encode(source, target, lut, '-hald-clut')
    with Image.open(source) as before, Image.open(target) as after:
        if after.format != 'JPEG' or before.size != after.size or not after.info.get('icc_profile'):
            raise ValueError('Цветовой этап не сохранил размер кадра или профиль sRGB.')
        after.load()


def process_frame(source, style, detector, work, output_dir, skin_mode='classic'):
    frame = {'input': source.name, 'status': 'ok', 'result': None, 'reasons': [],
             'preview': None, 'skin': None}
    name = f'{source.name}.jpg'
    relative = Path('готовые') / name
    try:
        original, skin, matte, _, frame['skin'], reason = render_stages(
            source, style, detector, work, skin_mode,
        )
        if reason:
            frame['reasons'].append(reason)
        final = work / 'color.jpg'
        apply_color(skin or original, final, style['lut'])
        # Moving within the output tree publishes only a completely encoded file.
        final.replace(output_dir / relative)
    except FRAME_ERRORS as exc:
        frame['status'] = 'error'
        frame['reasons'].append(error_detail(exc))
        return frame
    frame['result'] = relative.as_posix()
    add_background_review(output_dir / relative, matte, work, output_dir, name, frame)
    if frame['reasons']:
        frame['status'] = 'review'
    return frame


def style_settings(style):
    return {
        'smooth': style['smooth'], 'sheen': style['sheen'],
        'lut_sha256': sha256(style['lut'].read_bytes()).hexdigest(),
    }


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


@contextmanager
def prepared_detector():
    # Check the toolchain and load one detector before publishing results.
    run(magick_command()[0], '-version', capture_output=True)
    srgb_profile()
    with tempfile.TemporaryDirectory(prefix='portrait-series-') as work, open_detector(Path(work)) as detector:
        yield detector


def run_batch(input_dir, output_dir, profile_path, *, skin_mode='classic'):
    if skin_mode not in SKIN_MODES:
        raise ValueError(f'Неизвестный режим кожи: {skin_mode}')
    style = load_style(profile_path)
    images = select_images(input_dir, output_dir, style['lut'])
    report = {'style': style['name'], 'settings': {**style_settings(style), 'skin_mode': skin_mode},
              'summary': dict.fromkeys(('ok', 'review', 'error'), 0), 'frames': []}
    with prepared_detector() as detector:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / 'готовые').mkdir()
        for source in images:
            with tempfile.TemporaryDirectory(prefix='.frame-', dir=output_dir) as temporary:
                frame = process_frame(source, style, detector, Path(temporary), output_dir, skin_mode)
            report['frames'].append(frame)
            report['summary'][frame['status']] += 1
    write_report(output_dir / 'отчёт.json', report)
    return report


def run_sample(source, output_dir, profile_path, *, skin_mode='classic'):
    if skin_mode not in (*SKIN_MODES, 'compare'):
        raise ValueError(f'Неизвестный режим кожи: {skin_mode}')
    style = load_style(profile_path)
    if not source.is_file() or source.suffix.lower() not in SUPPORTS or source.resolve() == style['lut']:
        raise ValueError(f'Выберите поддерживаемый исходный кадр, а не LUT: {source}')
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f'Папка результата уже существует: {output_dir}')
    modes = SKIN_MODES if skin_mode == 'compare' else (skin_mode,)

    with prepared_detector() as detector, tempfile.TemporaryDirectory(prefix='portrait-sample-') as tmp:
        work = Path(tmp)
        proof = work / 'proof'
        stages_dir = proof / 'этапы'
        stages_dir.mkdir(parents=True)
        detected = None

        def same_landmarks(thumb, matte):
            nonlocal detected
            if detected is None:
                detected = detector(thumb, matte)
            # The sample does not analyse background candidates.
            return detected

        original = stages_dir / '01_исходник.jpg'
        skin_stages, color_stages = [], []
        variants = []
        landmarks = None
        for mode in modes:
            variant_dir = work / mode
            variant_dir.mkdir()
            base, skin, _, points, metrics, reason = render_stages(
                source, style, same_landmarks, variant_dir, mode,
            )
            if not original.exists():
                shutil.copyfile(base, original)
            if points and points.get('face_count') == 1:
                landmarks = points
            skin_file = None
            if skin is not None:
                skin_file = stages_dir / f'кожа_{mode}.jpg'
                shutil.copyfile(skin, skin_file)
                skin_stages.append((f'Кожа · {mode}', skin_file))
            # Both modes share the same fallback; don't show a fake skin comparison.
            if skin is None and color_stages and variants[0]['skin']['status'] == 'skipped':
                color = color_stages[0][1]
            else:
                color = stages_dir / f'цвет_{mode}.jpg'
                apply_color(skin or base, color, style['lut'])
                label = f'Цвет · {mode}' if skin is not None else 'Цвет · без ретуши кожи'
                color_stages.append((label, color))
            variants.append({
                'skin': metrics,
                'reason': reason,
                'skin_path': skin_file.relative_to(proof).as_posix() if skin_file else None,
                'color_path': color.relative_to(proof).as_posix(),
            })
        previews = save_preview([('Исходник', original), *skin_stages, *color_stages], proof, landmarks)
        report = {
            'input': source.name, 'style': style['name'], 'settings': style_settings(style),
            'original': original.relative_to(proof).as_posix(),
            'variants': variants, 'previews': previews,
        }
        write_report(proof / 'отчёт.json', report)
        shutil.copytree(proof, output_dir)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    create = actions.add_parser('style', help='Один раз сохранить профиль стиля с выбранным LUT')
    create.add_argument('lut', type=Path)
    create.add_argument('profile', type=Path)
    create.add_argument('--name', required=True)
    create.add_argument('--smooth', type=float, default=.80)
    create.add_argument('--sheen', type=float, default=.76)
    execute = actions.add_parser('run', help='Обработать фотографии из одной папки')
    execute.add_argument('input_dir', type=Path)
    execute.add_argument('output_dir', type=Path)
    execute.add_argument('--style', type=Path, required=True)
    execute.add_argument('--skin-mode', choices=SKIN_MODES, default='classic',
                         help='classic — прежняя ретушь; texture — эксперимент')
    sample = actions.add_parser('sample', help='Проба на одном кадре: исходник, кожа, цвет и кропы 100%')
    sample.add_argument('source', type=Path)
    sample.add_argument('output_dir', type=Path)
    sample.add_argument('--style', type=Path, required=True)
    sample.add_argument('--skin-mode', choices=(*SKIN_MODES, 'compare'), default='classic',
                        help='compare — оба способа ретуши с одним LUT')
    args = parser.parse_args(argv)
    try:
        if args.action == 'style':
            write_style(args.lut, args.profile, name=args.name, smooth=args.smooth, sheen=args.sheen)
            print(f'Стиль сохранён: {args.profile}')
            return 0
        if args.action == 'sample':
            report = run_sample(args.source, args.output_dir, args.style, skin_mode=args.skin_mode)
            print(f'Проба: {args.output_dir / report["previews"]["overall"]}')
            print(f'Отчёт: {args.output_dir / "отчёт.json"}')
            return 0
        report = run_batch(args.input_dir, args.output_dir, args.style, skin_mode=args.skin_mode)
    except FRAME_ERRORS as exc:
        print(error_detail(exc), file=sys.stderr)
        return 2
    counts = report['summary']
    print(f'Готово: {counts["ok"]}; проверить: {counts["review"]}; ошибки: {counts["error"]}.')
    print(f'Отчёт: {args.output_dir / "отчёт.json"}')
    return 1 if counts['error'] else 0


if __name__ == '__main__':
    sys.exit(main())
