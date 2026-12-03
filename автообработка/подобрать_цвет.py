#!/usr/bin/env python3
"""Approximate one Lightroom look from aligned before/after exports."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from обработать import SRGB, magick, run


def sample(path, tmp):
    run('sips','-M',SRGB,'relative','-s','format','png',path,'--out',tmp/'converted.png',
        capture_output=True)
    magick(tmp/'converted.png','-auto-orient','-resize','1080x1080>','-strip',tmp/'normalized.png')
    with Image.open(tmp/'normalized.png') as im:
        return np.array(im.convert('RGB'),dtype=np.float32)/255


def features(rgb):
    r,g,b=rgb.T
    y=.2126*r+.7152*g+.0722*b
    u,v=2*(r-y),2*(b-y)
    return np.column_stack((np.ones_like(y),y,y*y,y**3,y**4,y**5,
                           u,u*y,u*y*y,v,v*y,v*y*y,u*u,u*u*y,u*v,v*v,v*v*y))


def mat(x, y):
    return np.einsum('ij,jk->ik', x, y)


def smooth(z, lo, hi):
    z=np.clip((z-lo)/(hi-lo),0,1)
    return z*z*(3-2*z)


def apply(rgb, coef):
    correction=mat(features(rgb),coef)
    r,g,b=rgb.T
    y=.2126*r+.7152*g+.0722*b
    gray=np.repeat(y[:,None],3,axis=1)
    gain=np.clip(1.+mat(features(gray),coef).mean(axis=1)/np.maximum(y,.025),.8,1.13)
    # Saturated colors absent from the matching pair should not shift hue.
    guard=np.maximum(smooth(b-np.maximum(r,g),.06,.22),smooth(np.ptp(rgb,axis=1),.49,.82))
    return np.clip(rgb+correction*(1-guard[:,None])+rgb*(gain[:,None]-1)*guard[:,None],0,1)


def fit(a,b,seed=2055):
    if a.shape!=b.shape:
        raise ValueError('Для оценки нужны выровненные кадры одинакового размера.')
    a,b=(gaussian_filter(im,(1.2,1.2,0)) for im in (a,b))
    y,x=np.gradient(a.mean(-1))
    safe=np.flatnonzero((np.abs(x)+np.abs(y)<.045).ravel())
    rng=np.random.default_rng(seed)
    ids=rng.choice(safe,min(len(safe),65000),replace=False)
    x=a.reshape(-1,3)[ids]
    y=b.reshape(-1,3)[ids]
    f=features(x).astype(np.float64)
    d=(y-x).astype(np.float64)
    weights=np.ones(len(x))
    penalty=np.array([.7,1,1,1,1,1,2,3,5,2,4,6,8,12,10,8,12])*len(x)*.0000008
    for _ in range(4):
        wt=f*weights[:,None]
        coef=np.linalg.solve(np.einsum('ni,nj->ij',wt,f)+np.diag(penalty),
                             np.einsum('ni,nj->ij',wt,d))
        weights=np.minimum(1,.037/np.maximum(1e-8,np.linalg.norm(d-mat(f,coef),axis=1)))
    assert np.isfinite(coef).all()
    mean=lambda p,q:float(np.abs(p-q).mean()*255)
    return coef,mean(x,y),mean(apply(x,coef),y)


def run_fit(before,after,output):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='match-photo-look-') as d:
        t=Path(d)
        a,b=(sample(p,t) for p in (before,after))
        coef,start,end=fit(a,b)
        values=np.linspace(0,1,64,dtype=np.float32)
        rgb=np.stack([c.ravel(order='F') for c in np.meshgrid(values,values,values,indexing='ij')],axis=1)
        table=np.round(apply(rgb,coef)*65535).astype('>u2')
        (t/'hald.rgb').write_bytes(table.tobytes())
        magick('-size','512x512','-depth','16','-endian','MSB',f'rgb:{t/"hald.rgb"}',
               '-set','colorspace','sRGB','-define','png:color-type=2','-define','png:bit-depth=16',output)
        print(f'Разница RGB на паре калибровки (0…255): {start:.2f} → {end:.2f}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    run_fit(args.before,args.after,args.output)
