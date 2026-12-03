#!/usr/bin/env python3
"""Two independent, local skin passes. Does not apply the color preset."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from обработать import HERE, SRGB, encode, luminance, magick, rgb, run, skin_mask, smoothstep


def sheen_mask(raw, mask, span, lm):
    h,w = raw.shape[:2]
    shape = np.asarray(lm['contour'])*[w,h]
    across = (shape[-1]-shape[0])/span
    down = np.array([-across[1],across[0]])
    if np.dot(shape[len(shape)//2]-(shape[0]+shape[-1])*.5,down)<0:
        down = -down
    eyes = np.array([np.mean(lm[k],axis=0) for k in ('left_eye','right_eye')])*[w,h]
    nose = np.mean(lm['nose'],axis=0)*[w,h]
    lips = np.mean(lm['lips'],axis=0)*[w,h]
    yy,xx = np.ogrid[:h,:w]

    def zone(center,sx,sy):
        x,y = xx-center[0], yy-center[1]
        u,v = (x*across[0]+y*across[1])/span,(x*down[0]+y*down[1])/span
        return np.exp(-.5*((u/sx)**2+(v/sy)**2))

    eyes_center = eyes.mean(axis=0)
    dist = np.maximum(np.abs((eyes-nose)@across), span*.07)
    cheeks = [zone(eye+.38*(eye-eyes_center)+.28*span*down,.20,.21)*weight
              for eye,weight in zip(eyes,(dist/max(dist))**1.2)]
    chin = zone(.37*lips+.63*shape[len(shape)//2],.23,.14)*.8
    brow_center = (np.mean(lm['left_brow'],axis=0)+np.mean(lm['right_brow'],axis=0))*[w/2,h/2]
    forehead = zone(brow_center-.16*span*down,.24,.19)*.18
    light = gaussian_filter(luminance(raw), max(2., span*.015))
    safe = smoothstep(light, 82, 123)*(.20+.80*smoothstep(light, 135, 194))
    safe *= 1.-smoothstep(luminance(raw), 215, 249)
    weight = np.asarray(mask, dtype=np.float32)/255
    val = np.clip(weight*np.maximum.reduce([*cheeks,chin,forehead])*safe,0,1)
    return Image.fromarray(np.uint8(val*255+.5))


class NoUsableFace(ValueError):
    """No single face has landmarks reliable enough for skin retouching."""


def render(source, dest, smooth_amount=1., sheen_amount=1., *,
           detector=None, person_matte=None):
    with tempfile.TemporaryDirectory(prefix='skin-v2-') as temporary:
        t = Path(temporary)
        if detector is None:
            detector = t/'vision'
            run('swiftc','-O',HERE/'vision.swift','-o',detector)
        run('sips','-M',SRGB,'relative','-s','format','png',source,'--out',t/'source.png',
            capture_output=True)
        src = t/'oriented.png'
        magick(t/'source.png','-auto-orient','-strip',src)
        magick(src,'-resize','1600x1600>',t/'thumb.png')
        raw = rgb(t/'thumb.png')
        matte = t/'person.pgm'
        result = json.loads(run(detector,t/'thumb.png',matte,capture_output=True).stdout)
        if person_matte is not None and matte.is_file():
            shutil.copyfile(matte,person_matte)
        mask,span = skin_mask(raw,result,extended_forehead=True)
        if mask is None or not mask.getbbox():
            raise NoUsableFace('Нет одного уверенно найденного лица; ретушь кожи пропущена.')
        with Image.open(src) as im:
            w,h=im.size
        ratio=w/mask.width
        width=span*ratio
        edge=int(np.ceil(width*.112))+3
        bound=mask.getbbox()
        x,y = [max(0,int(p*ratio)-edge) for p in bound[:2]]
        r,b = [min(k,int(p*ratio)+edge+1) for p,k in zip(bound[2:],(w,h))]
        rect=f'{r-x}x{b-y}+{x}+{y}'
        sheen = sheen_mask(raw,mask,span,result)
        dest.mkdir(parents=True,exist_ok=False)
        for name,image in [('skin',mask),('sheen',sheen)]:
            image.save(t/f'{name}.png')
            magick(t/f'{name}.png','-resize',f'{w}x{h}!','-crop',rect,'+repage',t/f'{name}-roi.png')
        magick(src,'-crop',rect,'+repage',t/'patch.png')
        for k,sigma in enumerate((width*.00130,width*.0056,width*.027)):
            magick(t/'patch.png','-blur',f'0x{max(.8,sigma):.4f}','-depth','16',t/f'blur{k}.miff')

        magick(t/'patch.png',t/'blur0.miff',t/'blur1.miff',t/'blur2.miff',t/'skin-roi.png',
               '-channel','RGB','-fx',
               f'clamp(u[0]+{smooth_amount:.5f}*u[4].r*max(-0.047,min(0.047,'
               '0.31*(u[1]-u[0])+0.20*(u[2]-u[1])+0.47*(u[3]-u[2]))))',
               '+channel','-depth','16',t/'smooth.miff')
        magick(t/'smooth.miff',t/'sheen-roi.png','-channel','RGB','-fx',
               f'clamp(u[0]+{.061*sheen_amount:.5f}*u[1].r)',
               '+channel','-depth','16',t/'glow.miff')
        encode(src,dest/'01_исходник.jpg')
        for patch,name in [('smooth','02_выравнивание.jpg'),('glow','03_выравнивание_и_сияние.jpg')]:
            encode(src,dest/name,t/f'{patch}.miff','-geometry',f'+{x}+{y}',
                   '-compose','Copy','-composite')
        mask.save(dest/'маска_кожи.png')
        sheen.save(dest/'маска_сияния.png')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smooth',type=float,default=1.)
    parser.add_argument('--sheen',type=float,default=1.)
    args=parser.parse_args()
    if not all(0. <= x <= 1. for x in (args.smooth,args.sheen)):
        parser.error('--smooth и --sheen: 0…1')
    render(args.source,args.output,args.smooth,args.sheen)
