#!/usr/bin/env python3
"""Одна локальная доводка после Lightroom: кожа тела и продолжение фона."""
import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import PchipInterpolator

from обработать import SRGB, encode, luminance, magick, rgb, run, smoothstep
from финиш import localized


def image16(a):
    return Image.fromarray(np.uint16(np.clip(a,0,1)*65535+.5))


def body_matte(source,config):
    w,h=config['canvas']
    out=Image.new('L',(w,h))
    ImageDraw.Draw(out).polygon([tuple(p) for p in config['body']],fill=255)
    data=rgb(source)
    if data.shape[:2]!=(h,w):
        raise ValueError('Размер превью не совпадает с маской.')
    inside=np.asarray(out)>0
    weight=smoothstep(distance_transform_edt(inside),1,25)
    weight*=smoothstep(luminance(data),48,122)
    weight*=smoothstep(data[...,0]-data[...,1],6,27)
    yy,gain=np.array(config['tone_strength']).T
    weight*=np.clip(PchipInterpolator(yy,gain)(np.arange(h)),0,1)[:,None]
    return Image.fromarray(np.uint8(weight*255+.5))


def extend_section(source, width,height, canvas, bounds, rim_points, shoulder, path, stem):
    sw,sh=canvas
    x,y,re,be=bounds
    x,r=round(x*width/sw),round(re*width/sw)
    y,b=round(y*height/sh),round(be*height/sh)
    yy,xx=np.ogrid[y:b,x:r]
    px=xx*sw/width
    py=yy*sh/height
    xi,yi=np.array(rim_points).T
    rim=PchipInterpolator(xi,yi)(py)
    offset=px-rim
    if shoulder is None:
        alpha=smoothstep(offset,-29,-6)
        inside=rim-17
        move=inside-np.maximum(px-inside,0)*.54
        donor_y=np.broadcast_to(py,(b-y,r-x))
        soften=.78*smoothstep(offset,-9,29)
        sigma=7.5*width/sw
    else:
        sx,sy=np.array(shoulder).T
        limit=np.interp(px,sx,sy)
        alpha=smoothstep(offset,-13,-3)*(1.-smoothstep(py,limit-2.7,limit+.3))
        inside=rim-12
        move=inside-np.maximum(px-inside,0)*.19
        donor_y=np.broadcast_to(py-.82*np.maximum(py-728,0),(b-y,r-x))
        soften=.93*smoothstep(offset,-9,6)
        sigma=5.8*width/sw
    donor_x=np.minimum(px,move)
    image16((donor_x*width/sw-x)/(r-x-1)).save(path/f'{stem}-x.png')
    image16((donor_y*height/sh-y)/(b-y-1)).save(path/f'{stem}-y.png')
    image16(alpha).save(path/f'{stem}-matte.png')
    image16(soften).save(path/f'{stem}-blend.png')
    patch=path/f'{stem}-input.miff'
    donor=path/f'{stem}-donor.miff'
    soft=path/f'{stem}-soft.miff'
    rendered=path/f'{stem}-output.miff'
    rect=f'{r-x}x{b-y}+{x}+{y}'
    magick(source,'-crop',rect,'+repage',patch)
    magick(patch,path/f'{stem}-x.png',path/f'{stem}-y.png',
           '-interpolate','Bilinear','-channel','RGB','-fx',
           'u[0].p{u[1].r*(w-1),u[2].r*(h-1)}',
           '+channel','-depth','16',donor)
    magick(donor,'-blur',f'0x{sigma:.3f}','-depth','16',soft)
    magick(patch,donor,soft,path/f'{stem}-matte.png',path/f'{stem}-blend.png',
           '-channel','RGB','-fx','u[0]+u[3].r*(u[1]+u[4].r*(u[2]-u[1])-u[0])',
           '+channel','-depth','16',rendered)
    dest=path/f'{stem}-merged.png'
    magick(source,rendered,'-geometry',f'+{x}+{y}','-compose','Copy','-composite','-depth','16',dest)
    return dest


def render(source,config,output):
    with tempfile.TemporaryDirectory(prefix='body-tone-background-') as tmp:
        t=Path(tmp)
        run('sips','-M',SRGB,'relative','-s','format','png',source,'--out', t/'input.png',
            capture_output=True)
        src=t/'source.png'
        magick(t/'input.png','-auto-orient','-strip',src)
        with Image.open(src) as im:
            w,h=im.size
        sw,sh=config['canvas']
        if abs(w/h-sw/sh)>.001 or source.stem!=config['frame']:
            raise ValueError('Кадр не соответствует выбранным маскам.')
        magick(src,'-resize',f'{sw}x{sh}!',t/'analysis.png')
        skin=body_matte(t/'analysis.png',config)

        def tint(patch,matte,edited):
            colored=t/'tinted.miff'
            args=[v for name,gain in zip('RGB',config['rgb_gain'])
                  for v in ('-channel',name,'-evaluate','Multiply',f'{gain:.4f}','+channel')]
            magick(patch,*args,colored)
            magick(patch,colored,matte,'-channel','RGB','-fx',
                   'u[0]+u[2].r*(u[1]-u[0])','+channel','-depth','16',edited)

        tone=localized(src,skin,w,h,tint,t,'body')
        canvas=config['canvas']
        bg=extend_section(tone,w,h,canvas,(400,0,sw,360),config['top_rim'],None,t,'top')
        bg=extend_section(bg,w,h,canvas,(590,619,sw,789),config['lower_rim'],
                          config['shoulder'],t,'lower')
        output.mkdir(parents=True,exist_ok=False)
        encode(src,output/'01_её_Lightroom.jpg')
        encode(tone,output/'02_тон_кожи.jpg')
        encode(bg,output/'03_наш_финиш.jpg')
        skin.save(output/'маска_тона.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('config',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    render(args.input,json.loads(args.config.read_text()),args.dest)
