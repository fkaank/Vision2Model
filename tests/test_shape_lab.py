import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
import trimesh
from mesh_utils import prepare_image,validate_mesh,export_mesh,render_review

class TestShapeLab(unittest.TestCase):
    def test_mask_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t); Image.new('RGB',(8,8),'red').save(t/'in.png')
            a=Image.new('L',(8,8)); a.paste(255,(2,2,6,6)); a.save(t/'mask.png')
            self.assertEqual(prepare_image(t/'in.png',t/'mask.png').getchannel('A').getbbox(),(2,2,6,6))
            Image.new('L',(7,8)).save(t/'mask.png')
            with self.assertRaises(ValueError): prepare_image(t/'in.png',t/'mask.png')
    def test_empty_mask_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'empty.png'; Image.new('RGBA',(8,8)).save(p)
            with self.assertRaises(ValueError): prepare_image(p)
    def test_empty_mesh_rejected(self):
        with self.assertRaises(ValueError): validate_mesh(trimesh.Trimesh())
    def test_exports(self):
        mesh=trimesh.creation.box(extents=(1,2,3))
        props=validate_mesh(mesh); self.assertTrue(props['watertight']); self.assertAlmostEqual(props['volume'],6)
        with tempfile.TemporaryDirectory() as t:
            result=export_mesh(mesh,t); self.assertEqual(set(result),{'glb','obj','stl'})
            self.assertTrue(all(x['reimport']['faces']==12 for x in result.values()))
    def test_preview(self):
        mesh=trimesh.creation.icosphere(subdivisions=2)
        with tempfile.TemporaryDirectory() as t:
            render_review(mesh,t)
            with Image.open(Path(t)/'review_views.png') as im: self.assertEqual(im.size,(1200,848))
            with Image.open(Path(t)/'preview.png') as im: self.assertGreater(len(np.unique(np.asarray(im).reshape(-1,3),axis=0)),3)
    def test_real_benchmark_mask(self):
        root=Path(__file__).resolve().parents[1]; im=prepare_image(root/'examples/bracket.png',root/'examples/bracket_mask.png')
        self.assertEqual(im.size,(1024,1024)); self.assertEqual(im.getchannel('A').getextrema(),(0,255))
        self.assertEqual(np.count_nonzero(np.asarray(im.getchannel('A'))),305957)

    def test_retained_fixtures(self):
        root=Path(__file__).resolve().parents[1] / 'examples'
        self.assertEqual(len(list((root/'fixtures').glob('*.png'))),4)
        masks=list((root/'reference_masks').glob('*.png'))
        self.assertEqual(len(masks),3)
        for mask in masks:
            with self.subTest(mask=mask.name):
                im=prepare_image(root/'fixtures'/mask.name,mask)
                self.assertEqual(im.getchannel('A').getextrema(),(0,255))

if __name__=='__main__': unittest.main()
