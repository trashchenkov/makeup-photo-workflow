from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from ретушь_v2 import NoUsableFace, render, skin_diagnostics, texture_smooth


HAS_MAGICK = shutil.which('magick') or (sys.platform == 'linux' and shutil.which('convert'))


class SkinDiagnosticsTests(unittest.TestCase):
    def test_weak_mask_is_not_measured_only_on_its_nonzero_pixels(self):
        result = {'face_count': 1, 'contour': [[.20,.45],[.50,.77],[.80,.45]]}
        values = np.zeros((160,120),np.uint8)
        values[64:80,48:72] = 2
        mask = Image.fromarray(values)
        metrics = skin_diagnostics(result,mask,72)
        self.assertEqual(metrics['mask_peak'],2/255)
        self.assertGreater(metrics['mask_mean'],0)
        self.assertLess(metrics['mask_mean'],metrics['mask_peak'])
        self.assertEqual(metrics['active_fraction'],0)
        self.assertEqual(metrics['strong_fraction'],0)
        self.assertIs(metrics['landmarks'],result)


@unittest.skipUnless(HAS_MAGICK, 'ImageMagick texture and frame round trip')
class TextureExperimentTests(unittest.TestCase):
    def filtered_pixels(self, raw, weights, amount=1.):
        with TemporaryDirectory() as temporary:
            d=Path(temporary)
            patch,mask,dest=d/'patch.png',d/'mask.png',d/'out.png'
            Image.fromarray(raw).save(patch)
            Image.fromarray(weights).save(mask)
            texture_smooth(patch,mask,dest,d,260,amount)
            with Image.open(dest) as result:
                return np.asarray(result.convert('RGB'),dtype=np.int16)

    def test_flat_color_has_no_unintended_shift(self):
        raw=np.full((60,80,3),(180,138,124),np.uint8)
        weights=np.full(raw.shape[:2],255,np.uint8)
        actual=self.filtered_pixels(raw,weights)
        np.testing.assert_array_equal(actual,raw)

    def test_saturated_pixel_uses_one_bound_for_all_channels(self):
        raw=np.full((60,96,3),(240,202,168),np.uint8)
        raw[:,42:54]=(255,95,60)
        weights=np.full(raw.shape[:2],255,np.uint8)
        output=self.filtered_pixels(raw,weights)
        # Broad blur tries to lighten the center of the dark band, but red
        # has no headroom. Do not brighten only green/blue and change color.
        np.testing.assert_array_equal(output[:,47:49],raw[:,47:49])
        self.assertTrue(np.any(output[:,:42] != raw[:,:42]))

    def test_low_frequency_changes_but_fine_residual_chroma_and_protection_remain(self):
        xs=np.arange(192)
        broad=np.rint(12*np.sin(2*np.pi*xs/40)).astype(np.int16)
        detail=5*(-1)**xs
        stripe=(broad+detail)[:,None]+[160,121,100]
        raw=np.broadcast_to(stripe,(64,192,3)).astype(np.uint8)
        weights=np.full(raw.shape[:2],255,np.uint8)
        weights[:20]=0
        output=self.filtered_pixels(raw,weights)
        np.testing.assert_array_equal(output[:20],raw[:20])
        source=raw[40,:,0].astype(np.int16)
        result=output[40,:,0]
        source_tone=gaussian_filter1d(source.astype(float),2)
        result_tone=gaussian_filter1d(result.astype(float),2)
        roi=slice(24,-24)
        self.assertLess(result_tone[roi].std(),.8*source_tone[roi].std())
        self.assertLess(np.abs((result-result_tone)-(source-source_tone))[roi].max(),1)
        # Writing the PNG and reading it as RGB quantizes each channel.
        self.assertLessEqual(np.abs(output[...,0]-output[...,1]-39).max(),1)
        self.assertLessEqual(np.abs(output[...,1]-output[...,2]-21).max(),1)

    def test_unusable_face_returns_diagnostics_without_an_output_directory(self):
        with TemporaryDirectory() as temporary:
            d=Path(temporary)
            input_path,output_dir=d/'input.png',d/'output'
            Image.new('RGB',(120,160),'gray').save(input_path)
            with self.assertRaises(NoUsableFace) as raised:
                render(input_path,output_dir,skin_mode='texture',
                       detector=lambda *_: {'face_count':2})
            self.assertEqual(raised.exception.diagnostics['face_count'],2)
            self.assertEqual(raised.exception.diagnostics['mask_peak'],0)
            self.assertFalse(output_dir.exists())
