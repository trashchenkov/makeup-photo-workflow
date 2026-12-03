#!/usr/bin/env python3
"""Собрать проверяемую цепочку портретной обработки на macOS."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image

from обработать import FONT, SRGB, encode, run
from ретушь_v2 import render as render_skin
from финиш import render as render_local
from тон_и_фон import render as render_tone_background


START = {
    'original': ('исходник', 'Исходник'),
    'skin': ('вход_после_кожи', 'Вход после ретуши кожи'),
    'lightroom': ('вход_Lightroom', 'Вход после Lightroom'),
}
SUPPORTS = {'.jpg', '.jpeg', '.heic', '.heif', '.png', '.tif', '.tiff'}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='Исходник или промежуточный файл')
    p.add_argument('output', type=Path, help='Новая папка результатов')
    p.add_argument('--start', choices=START, default='original')
    p.add_argument('--smooth', type=float)
    p.add_argument('--sheen', type=float)
    p.add_argument('--lut', type=Path, help='Явно выбранный Hald CLUT PNG')
    p.add_argument('--finish-kind', choices=('local', 'tone-background'))
    p.add_argument('--finish-config', type=Path, help='Размеченные зоны этого кадра')
    p.add_argument('--original', type=Path, help='Исходник только для сравнения при старте с промежуточного файла')
    p.add_argument('--reference', type=Path, help='Сравнение; не участвует в обработке')
    return p


def validate(args):
    if not args.input.is_file() or args.input.suffix.lower() not in SUPPORTS:
        raise ValueError(f'Не найден поддерживаемый входной файл: {args.input}')
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f'Папка результата уже существует: {args.output}')
    for name, value in [('smooth', args.smooth), ('sheen', args.sheen)]:
        if value is not None and (args.start != 'original' or not 0 <= value <= 1):
            raise ValueError(f'--{name}: число 0…1 только для входного исходника.')
    if args.start == 'lightroom' and args.lut is not None:
        raise ValueError('Вход Lightroom уже содержит цвет. Не применяйте LUT повторно.')
    if bool(args.finish_kind) != bool(args.finish_config):
        raise ValueError('--finish-kind и --finish-config задаются вместе.')
    if args.finish_kind and args.start != 'lightroom' and args.lut is None:
        raise ValueError('Для финиша нужен явный LUT или вход после Lightroom.')
    if args.start == 'original' and args.original is not None:
        raise ValueError('При --start original вход уже является исходником.')
    for context in (args.original, args.reference):
        if context is not None and (
            not context.is_file() or context.suffix.lower() not in SUPPORTS
        ):
            raise ValueError(f'Не найден файл для сравнения: {context}')
    if args.lut is not None:
        if not args.lut.is_file():
            raise ValueError(f'Не найден LUT: {args.lut}')
        with Image.open(args.lut) as im:
            w,h = im.size
            level = round(w**(1/3))
            if im.format != 'PNG' or w != h or level**3 != w or level < 2:
                raise ValueError('Нужен квадратный Hald CLUT PNG со стороной — кубом уровня.')
    if args.finish_config is None:
        return None
    config = json.loads(args.finish_config.read_text())
    if not isinstance(config, dict) or args.input.stem not in (
        config.get('frame'), config.get('source_frame')
    ):
        raise ValueError('Поле frame или source_frame не соответствует входному кадру.')
    keys = {
        'local': {'canvas', 'skin', 'protect', 'flyaway', 'background_bottom'},
        'tone-background': {'canvas', 'body', 'rgb_gain', 'tone_strength',
                            'top_rim', 'lower_rim', 'shoulder'},
    }[args.finish_kind]
    if missing := keys.difference(config):
        raise ValueError(f'В настройках финиша не хватает полей: {", ".join(sorted(missing))}')
    return config


def normalized_jpeg(source, dest, t):
    png = t/'normalized-input.png'
    run('sips','-M',SRGB,'relative','-s','format','png',source,'--out',png,capture_output=True)
    encode(png,dest,'-auto-orient')


def assemble(args, config, directory):
    published = directory/'result'
    published.mkdir()
    steps = []
    active = None

    def stage(number, filename, label, role='output'):
        nonlocal active
        result = published/f'{number:02d}_{filename}.jpg'
        steps.append({'file': result.name, 'label': label, 'role': role})
        if role in ('input','output'):
            active = result
        return result

    if args.original is not None:
        original = stage(0,'исходник_для_сравнения','Исходник для сравнения','context')
        normalized_jpeg(args.original,original,directory)
    name,label = START[args.start]
    initial = stage(1,name,label,'input')
    amounts = None
    if args.start == 'original':
        s, h = [1. if x is None else x for x in (args.smooth,args.sheen)]
        amounts = {'smooth':s,'sheen':h}
        if s or h:
            temporary = directory/'skin'
            render_skin(args.input,temporary,s,h)
            shutil.copyfile(temporary/'01_исходник.jpg',initial)
            shutil.copyfile(temporary/'03_выравнивание_и_сияние.jpg',
                            stage(2,'наша_кожа','Наша ретушь кожи'))
        else:
            normalized_jpeg(args.input,initial,directory)
    else:
        normalized_jpeg(args.input,initial,directory)
    if args.lut is not None:
        prior = active
        encode(prior,stage(3,'наш_цвет','Наш цвет'),args.lut,'-hald-clut')
    if config is not None:
        temporary = directory/'finish'
        prior = active
        if args.finish_kind == 'local':
            render_local(prior,config,temporary)
        else:
            # Frame identity was validated against the original input path.
            render_tone_background(prior,{**config,'frame':prior.stem},temporary)
        shutil.copyfile(temporary/'03_наш_финиш.jpg',
                        stage(4,'наш_финиш','Наш финиш'))
    if args.reference is not None:
        ref = stage(5,'эталон','Ручной эталон','reference')
        normalized_jpeg(args.reference,ref,directory)

    with Image.open(initial) as main:
        size = main.size
    for entry in steps:
        with Image.open(published/entry['file']) as im:
            if entry['role'] in ('context','reference'):
                if abs(size[0]/size[1] - im.width/im.height) > .025:
                    raise ValueError(f'Другой формат или ориентация: {entry["file"]}. Проверьте пару.')
            elif im.size != size or not im.info.get('icc_profile'):
                raise ValueError(f'Размер или цветовой профиль изменился: {entry["file"]}')

    if len(steps) > 1:
        cmds = [item for step in steps for item in
                ('-label', step['file'][:2]+' · '+step['label'],published/step['file'])]
        grid = directory/'grid.miff'
        run('magick','montage','-limit','thread','4','-font',FONT,'-pointsize','33',
            '-background','#232323','-fill','#f4f4f4',*cmds,'-tile',f'{len(steps)}x1',
            '-geometry','810x1440+12+10',grid)
        encode(grid,published/'сравнение_в_ряд.jpg')
    report = {
        'input':str(args.input.resolve()), 'start':args.start, 'size':list(size),
        'skin':amounts, 'lut':str(args.lut.resolve()) if args.lut else None,
        'finish':{'kind':args.finish_kind,'config':str(args.finish_config.resolve()),
                  'regions':'manual'} if config is not None else None,
        'original_for_comparison':str(args.original.resolve()) if args.original else None,
        'reference':str(args.reference.resolve()) if args.reference else None,
        'steps':steps, 'result':active.name,
    }
    (published/'отчёт.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return published, report


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    try:
        config=validate(args)
        out=args.output
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.portrait-',dir=out.parent) as temporary:
            bundle,report=assemble(args,config,Path(temporary))
            if out.exists() or out.is_symlink():
                raise ValueError(f'Папка результата уже существует: {out}')
            bundle.rename(out)
    except (ValueError,OSError) as exc:
        p.exit(2,f'{exc}\n')
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors='replace').strip() if isinstance(exc.stderr, bytes) else exc.stderr
        p.exit(2,f'Обработка остановлена: {exc.cmd[0]} (код {exc.returncode}). {detail or ""}\n')
    label = 'Результат' if any(step['role']=='output' for step in report['steps']) else 'Вход без новых правок'
    print(f'{label}: {out/report["result"]}')
    if len(report['steps'])>1:
        print(f'Сравнение: {out/"сравнение_в_ряд.jpg"}')


if __name__=='__main__':
    main()
