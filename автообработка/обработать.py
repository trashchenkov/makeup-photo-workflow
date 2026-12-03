#!/usr/bin/env python3
"""Local macOS batch pilot: skin + color, then reviewable background cleanup."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SRGB = '/System/Library/ColorSync/Profiles/sRGB Profile.icc'
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'


def run(*args, **kw):
    return subprocess.run([str(x) for x in args], check=True, **kw)


def magick(*args):
    run('magick', '-limit', 'thread', '4', *args)


def encode(input_path, output_path, *args):
    magick(input_path, *args, '-strip', '-profile', SRGB,
           '-sampling-factor', '4:4:4', '-quality', '96', output_path)


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float32)


def luminance(a):
    return a[..., 0]*.2126 + a[..., 1]*.7152 + a[..., 2]*.0722


def smoothstep(separation, start, end):
    z = np.clip((separation - start) / (end - start), 0., 1.)
    return z*z*(3.-2.*z)


def polygon_mask(size, pts):
    canvas = Image.new('L', size)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(canvas) > 0


def skin_mask(a, results, *, extended_forehead=False):
    required = ['contour', 'left_eye', 'right_eye', 'left_brow',
                'right_brow', 'lips', 'nose']
    if results['face_count'] != 1 or any(not results.get(k) for k in required):
        return None, 0.
    h, w = a.shape[:2]
    pts = {k: np.asarray(results[k])*[w,h] for k in required}
    jaw = pts['contour']
    left, right = jaw[0], jaw[-1]
    across = right-left
    span = np.linalg.norm(across)
    if span < 65:
        return None, 0.
    across /= span
    center = (left+right)*.5
    up = np.array([across[1], -across[0]])
    if np.dot(up, jaw[len(jaw)//2]-center)>0:
        up = -up
    arc = ((.41,.18),(.29,.31),(.105,.399),(-.105,.399),(-.29,.31),(-.41,.18))
    if extended_forehead:
        arc = ((.415,.235),(.30,.46),(.105,.60),(-.105,.60),(-.30,.46),(-.415,.235))
    upper = [center + span*(x*across+y*up) for x,y in arc]
    face = polygon_mask((w,h), np.vstack([jaw, upper]))
    inner = ndi.distance_transform_edt(face)
    mask = smoothstep(inner, span*.029, span*.078)
    for key in required[1:]:
        # Do not include the wing of the eyeliner or edge of contour makeup.
        margin = .062 if 'eye' in key else .044
        outline = pts[key]
        if 'eye' in key:
            # The gap from lashes to brows includes eyeshadow, even with closed eyes.
            socket = np.vstack([outline,pts[key.replace('eye','brow')]])-center
            x0,x1 = (socket@across).min(),(socket@across).max()
            y0,y1 = (socket@up).min(),(socket@up).max()
            outline = [center+x*across+y*up for x,y in
                       ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]
        avoid = polygon_mask((w,h),outline)
        if not avoid.any():
            return None, 0.
        mask *= smoothstep(ndi.distance_transform_edt(~avoid), span*margin, span*(margin+.03))
    hand_points = results.get('hand_points',[])
    if hand_points:
        drawing = Image.new('L',(w,h))
        brush = ImageDraw.Draw(drawing)
        for x,y in np.asarray(hand_points)*[w,h]:
            r = .055*span
            brush.ellipse((x-r,y-r,x+r,y+r),fill=255)
        mask *= smoothstep(ndi.distance_transform_edt(np.asarray(drawing)==0),0.,span*.035)
    luma = luminance(a)
    skin = luma[mask>.8]
    if skin.size < 100:
        return None, 0.
    center_luma = float(np.median(skin))
    mask *= smoothstep(luma, center_luma*.52, center_luma*.76)
    mask *= 1. - .45*smoothstep(luma, 218., 249.)
    # Red-neutral gate limits leakage into dark hair and the background.
    mask *= smoothstep(a[...,0]-a[...,1], 5., 23.)
    return Image.fromarray(np.uint8(mask*255+.5)), float(span)


def soften(src, mask, span, width, height, strength, stage):
    bbox = mask.getbbox()
    if bbox is None:
        return src
    ratio = width/mask.width
    sigma = float(np.clip(span*ratio*.009, 4., 17.))
    radius = int(4*sigma+3)
    x,y = [max(0, int(t*ratio)-radius) for t in bbox[:2]]
    r,b = [min(k, int(t*ratio)+radius+1) for t,k in zip(bbox[2:],(width,height))]
    rect = f'{r-x}x{b-y}+{x}+{y}'
    mask.save(stage/'skin.png')
    magick(stage/'skin.png', '-resize', f'{width}x{height}!', '-crop', rect, '+repage', stage/'patchmask.png')
    magick(src, '-crop', rect, '+repage', stage/'patch.png')
    magick(stage/'patch.png', '-blur', f'0x{sigma*.185:.3f}', '-depth', '16', stage/'small.miff')
    magick(stage/'patch.png', '-blur', f'0x{sigma:.3f}', '-depth', '16', stage/'broad.miff')
    magick(stage/'patch.png', stage/'small.miff', stage/'broad.miff', stage/'patchmask.png',
           '-channel', 'RGB', '-fx',
           f'clamp(u[0]+u[3].r*{strength:.5f}*max(-0.045,min(0.045,u[2]-u[1])))',
           '+channel', '-depth', '16', stage/'soft.miff')
    magick(src, stage/'soft.miff', '-geometry', f'+{x}+{y}',
           '-compose', 'Copy', '-composite', '-depth', '16', stage/'skin-result.png')
    return stage/'skin-result.png'


def candidates(raw, foreground):
    h,w = raw.shape[:2]
    if foreground is None:
        return []
    fg = np.asarray(foreground.resize((w,h),Image.Resampling.BILINEAR)) >= 24
    if not fg.any() or fg.mean() > .98:
        return []
    safe = ndi.distance_transform_edt(~fg) > w*.039
    luma = luminance(raw)
    dog = ndi.gaussian_filter(luma,.8)-ndi.gaussian_filter(luma,4.)
    y,x = np.where((dog>=8.) & (dog==ndi.maximum_filter(dog,size=11)) & safe)
    points = []
    for cy,cx in zip(y,x):
        if cy<17 or cy>h*.55 or cx<17 or cx>=w-17:
            continue
        tile = raw[cy-15:cy+16,cx-15:cx+16]
        yy,xx = np.ogrid[-15:16,-15:16]
        r = np.hypot(yy,xx)
        ring_values = tile[(r>=8)&(r<=13)]
        ring_luma = luminance(ring_values)
        contrast = float(luma[cy,cx] - np.median(ring_luma))
        if contrast < 22 or np.median(ring_luma) > 86 or np.std(ring_luma) > 5.5:
            continue
        delta = luminance(tile) - np.median(ring_luma)
        bright = delta>max(9.,contrast*.23)
        labels,_ = ndi.label(bright)
        label = labels[15,15]
        if not label:
            continue
        qq = r[labels==label]
        if len(qq)<3 or len(qq)>80 or qq.max()>6.4:
            continue
        points.append({'x':int(cx), 'y':int(cy), 'radius':max(3.5, float(qq.max())+1.75),
                       'score':float(dog[cy,cx])})
    return sorted(points,key=lambda p:(-p['score'],p['y'],p['x']))[:6]


def preview(source, output, points):
    draw = []
    for i,p in enumerate(points,1):
        x,y = p['x'],p['y']
        r = max(p['radius']+6,14)
        draw.extend([f'circle {x},{y} {x+r:.2f},{y}', f"text {x+r+4:.2f},{y+5} '{i}'"])
    cmd = ['-fill', 'none', '-stroke', '#41f0ff', '-strokewidth', '2',
           '-font', FONT, '-pointsize', '24', '-draw', ' '.join(draw)] if draw else []
    encode(source,output,*cmd)


def batch(target, inputs, strength, keep_stages, lut):
    if len({p.stem for p in inputs}) != len(inputs):
        raise ValueError('Имена входных кадров должны различаться.')
    for p in inputs:
        if not p.is_file() or not re.fullmatch(r'[\w -]+', p.stem):
            raise ValueError(f'Не удалось использовать входной путь: {p}')
    target.mkdir(parents=True, exist_ok=False)
    (target/'кадры').mkdir()
    (target/'фон').mkdir()
    if keep_stages:
        (target/'до_цвета').mkdir()
    report = {}
    with tempfile.TemporaryDirectory(prefix='portrait-batch-') as tmp:
        tmp = Path(tmp)
        detector = tmp/'vision'
        run('swiftc','-O',HERE/'vision.swift','-o',detector)
        for p in inputs:
            with tempfile.TemporaryDirectory(dir=tmp) as stage:
                stage = Path(stage)
                run('sips','-M',SRGB,'relative','-s','format','png',p,
                    '--out',stage/'sips.png',stdout=subprocess.DEVNULL)
                src = stage/'source.png'
                magick(stage/'sips.png','-auto-orient','-strip',src)
                analysed = stage/'analysis.png'
                magick(src,'-resize','1600x1600>','-strip',analysed)
                full_size = Image.open(src).size
                data = rgb(analysed)
                matte = stage/'person.pgm'
                result = run(detector,analysed,matte,capture_output=True)
                detected = json.loads(result.stdout)
                mask, span = skin_mask(data, detected)
                skin = mask is not None and mask.getbbox() is not None and strength>0
                image = soften(src,mask,span,*full_size,strength,stage) if skin else src
                if keep_stages and skin:
                    encode(image,target/'до_цвета'/f'{p.stem}_только_кожа.jpg')
                output = target/'кадры'/f'{p.stem}_кожа_цвет.jpg'
                encode(image,output,lut,'-hald-clut')
                thumb = stage/'thumb.png'
                magick(output,'-resize',f'{data.shape[1]}x{data.shape[0]}!','-strip',thumb)
                if matte.exists():
                    with Image.open(matte) as m:
                        points = candidates(rgb(thumb),m)
                else:
                    points = []
                for i,point in enumerate(points,1):
                    point['id'] = i
                if points:
                    preview(thumb,target/'фон'/f'{p.stem}_кандидаты.jpg',points)
                if skin:
                    mask.save(target/'фон'/f'{p.stem}_маска_кожи.png')
                report[p.stem] = {'skin_applied':skin,'face_count':detected['face_count'],
                                  'size':full_size,'analysis_size':[data.shape[1],data.shape[0]],
                                  'candidates':points}
                (target/'отчёт.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                print(f'{p.stem}: кожа {"да" if skin else "нет"}; точек на проверку: {len(points)}',flush=True)


def finish(target, selections):
    report = json.loads((target/'отчёт.json').read_text())
    checked = {}
    for selection in selections:
        frame, sep, num = selection.rpartition(':')
        if not sep or not num.isdecimal() or frame not in report:
            raise ValueError(f'Неизвестное фото или номер точки: {selection}')
        valid = {p['id']:p for p in report[frame]['candidates']}
        if int(num) not in valid:
            raise ValueError(f'Нет такой точки: {selection}')
        checked.setdefault(frame,{})[int(num)] = valid[int(num)]
    for frame, selected in checked.items():
        base = target/'кадры'/f'{frame}_кожа_цвет.jpg'
        output = target/'кадры'/f'{frame}_кожа_цвет_фон.jpg'
        if output.exists():
            raise FileExistsError(output)
        source = rgb(base)
        h,w = source.shape[:2]
        aw,ah = report[frame]['analysis_size']
        with tempfile.TemporaryDirectory(prefix='portrait-clean-') as tmp:
            tmp = Path(tmp)
            current = base
            for i,point in selected.items():
                x,y = round(point['x']*w/aw),round(point['y']*h/ah)
                r = point['radius']*max(w/aw,h/ah)
                gap = int(np.ceil(r*2.6))
                xx,yy = np.meshgrid(np.arange(-gap,gap+1),np.arange(-gap,gap+1))
                distance = np.hypot(xx,yy)
                samples = source[y-gap:y+gap+1,x-gap:x+gap+1][(distance>r*1.8)&(distance<r*2.5)]
                v = np.uint8(np.median(samples,axis=0).round())
                tint = '#'+''.join(f'{c:02x}' for c in v)
                canvas = 2*gap+1
                patch = tmp/'patch.png'
                matte = tmp/'feather.png'
                magick('-size',f'{canvas}x{canvas}', 'xc:black', '-fill', 'white', '-draw',
                       f'circle {gap},{gap} {gap+r},{gap}', '-colorspace', 'Gray',
                       '-blur',f'0x{max(.8,r*.24):.3f}',matte)
                # Keep the fill color constant across the feathered edge.
                magick('-size',f'{canvas}x{canvas}',f'xc:{tint}',matte,
                       '-alpha','off','-compose','CopyOpacity','-composite',patch)
                dest = tmp/f'composite-{i}.png'
                magick(current,patch,'-geometry',f'+{x-gap}+{y-gap}','-composite',dest)
                current = dest
            encode(current,output)
            print(f'{output}: удалены подтверждённые точки {", ".join(map(str,selected))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    edit = sub.add_parser('run')
    edit.add_argument('--strength',type=float,default=.46)
    edit.add_argument('--keep-stages',action='store_true')
    edit.add_argument('--lut',type=Path,required=True,help='Hald CLUT PNG для этой съёмки')
    edit.add_argument('target',type=Path)
    edit.add_argument('inputs',type=Path,nargs='+')
    clean = sub.add_parser('finish')
    clean.add_argument('target',type=Path)
    clean.add_argument('selections',nargs='+',help='IMG_1234:1')
    args = parser.parse_args()
    if args.action=='run':
        if not 0<=args.strength<=.8:
            parser.error('--strength: 0…0.8')
        if not args.lut.is_file():
            parser.error(f'Не найден LUT: {args.lut}')
        batch(args.target,args.inputs,args.strength,args.keep_stages,args.lut)
    else:
        finish(args.target,args.selections)


if __name__=='__main__':
    main()
