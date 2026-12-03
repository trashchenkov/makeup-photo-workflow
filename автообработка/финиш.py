#!/usr/bin/env python3
"""Пилот точечного финиша JPEG после цвета (области задаются явно)."""
import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw, ImageFilter
import numpy as np

from обработать import SRGB, encode, magick, run, smoothstep


def localized(src, mask, width, height, operation, temp, name):
    scale = width/mask.width
    x,y,r,b = mask.getbbox()
    gap = max(24,round(12*scale))
    x,y = max(0,round(x*scale)-gap),max(0,round(y*height/mask.height)-gap)
    r,b = min(width,round(r*scale)+gap),min(height,round(b*height/mask.height)+gap)
    region = f'{r-x}x{b-y}+{x}+{y}'
    mask.save(temp/f'{name}-mask.png')
    matte, patch = temp/f'{name}-matte.png',temp/f'{name}-patch.png'
    magick(temp/f'{name}-mask.png','-resize',f'{width}x{height}!','-crop',region,'+repage',matte)
    magick(src,'-crop',region,'+repage',patch)
    edited = temp/f'{name}-edit.miff'
    operation(patch,matte,edited)
    output = temp/f'{name}-output.png'
    magick(src,edited,'-geometry',f'+{x}+{y}','-compose','Copy','-composite','-depth','16',output)
    return output


def make_masks(config):
    w,h=config['canvas']
    skin=Image.new('L',(w,h))
    brush=ImageDraw.Draw(skin)
    for cx,cy,rx,ry in config['skin']:
        brush.ellipse((cx-rx,cy-ry,cx+rx,cy+ry), fill=255)
    skin=skin.filter(ImageFilter.GaussianBlur(4.0))
    protected=Image.new('L',(w,h),255)
    protect=ImageDraw.Draw(protected)
    for outline in config['protect']:
        protect.polygon([tuple(p) for p in outline],fill=0)
    protected=protected.filter(ImageFilter.GaussianBlur(1.1))
    keep=np.asarray(protected,dtype=np.float32)/255
    a=np.asarray(skin,dtype=np.float32)*smoothstep(keep,.80,1.)
    a[a<1]=0
    skin=Image.fromarray(a.round().astype(np.uint8))

    flyaway=Image.new('L',(w,h))
    brush=ImageDraw.Draw(flyaway)
    points=[tuple(p) for p in config['flyaway']]
    brush.line(points,fill=255,width=8,joint='curve')
    for x,y in (points[0],points[-1]):
        brush.ellipse((x-4,y-4,x+4,y+4),fill=255)
    flyaway=flyaway.filter(ImageFilter.GaussianBlur(1.3))
    vertical=1.-smoothstep(np.arange(h,dtype=float),*config['background_bottom'])
    a=np.asarray(flyaway,dtype=np.float32)*vertical[:,None]
    a[a<1]=0
    return skin, Image.fromarray(a.round().astype(np.uint8))


def render(source,config,output):
    with tempfile.TemporaryDirectory(prefix='local-finish-') as tmp:
        t=Path(tmp)
        run('sips','-M',SRGB,'relative','-s','format','png',source,'--out',t/'image.png',
            capture_output=True)
        src=t/'source.png'
        magick(t/'image.png','-auto-orient','-strip',src)
        with Image.open(src) as im:
            w,h=im.size
        a,b=config['canvas']
        if abs(w/h-a/b)>.001:
            raise ValueError('Маска задана для другой ориентации или пропорции кадра.')
        skin, flyaway = make_masks(config)
        scale=w/a

        def smooth(patch,matte,edited):
            near, far = t/'near.miff',t/'far.miff'
            magick(patch,'-blur',f'0x{.65*scale:.3f}','-depth','16',near)
            magick(patch,'-blur',f'0x{3.1*scale:.3f}','-depth','16',far)
            magick(patch,near,far,matte,'-channel','RGB','-fx',
                   'clamp(u[0]+u[3].r*(0.30*(u[1]-u[0])+0.48*(u[2]-u[1])))',
                   '+channel','-depth','16',edited)

        def erase(patch,matte,edited):
            med=int(round(6.2*scale))|1
            clean=t/'median.miff'
            magick(patch,'-statistic','Median',f'{med}x{med}',clean)
            magick(patch,clean,matte,'-channel','RGB','-fx',
                   'u[0]*(1-u[2].r)+u[1]*u[2].r','+channel','-depth','16',edited)

        ret=localized(src,skin,w,h,smooth,t,'skin')
        fin=localized(ret,flyaway,w,h,erase,t,'hair')
        output.mkdir(parents=True,exist_ok=False)
        encode(src,output/'01_её_Lightroom.jpg')
        encode(ret,output/'02_локальная_гладкость.jpg')
        encode(fin,output/'03_наш_финиш.jpg')
        skin.save(output/'маска_гладкости.png')
        flyaway.save(output/'маска_волоска.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    parser.add_argument('selection',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    selection=json.loads(args.selection.read_text())
    if args.photo.stem!=selection.get('frame'):
        parser.error('Маска не соответствует имени кадра.')
    render(args.photo,selection,args.output)
