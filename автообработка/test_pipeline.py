from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import unittest
import tempfile
import numpy as np
from PIL import Image

spec = spec_from_file_location('pipeline', Path(__file__).with_name('обработать.py'))
pipeline = module_from_spec(spec)
spec.loader.exec_module(pipeline)


class PipelineTests(unittest.TestCase):
    def test_no_face_or_multiple_faces(self):
        data = np.zeros((320,180,3), dtype=np.float32)
        for count in (0,2):
            self.assertEqual(pipeline.skin_mask(data, {'face_count':count}), (None,0.))

    def test_background_respects_subject_and_upper_region(self):
        rgb = np.full((600,338,3),35,dtype=np.float32)
        fg = np.zeros(rgb.shape[:2],dtype=np.uint8)
        fg[100:580,150:260] = 255
        for y,x in [(70,70),(150,170),(390,50)]:
            rgb[y-1:y+2,x-1:x+2] = 135
        p = pipeline.candidates(rgb,Image.fromarray(fg))
        self.assertEqual([(i['x'],i['y']) for i in p],[(70,70)])
        self.assertEqual(pipeline.candidates(rgb,None),[])
        self.assertEqual(pipeline.candidates(rgb, Image.fromarray(np.zeros_like(fg))),[])

    def test_unknown_spot_refused_before_any_write(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'отчёт.json').write_text('{"IMG_0001":{"candidates":[]}}')
            with self.assertRaises(ValueError):
                pipeline.finish(folder,['IMG_0001:1'])
            self.assertEqual(len(list(folder.iterdir())),1)


if __name__ == '__main__':
    unittest.main()
