import io, json, tempfile, time, unittest, zipfile, sys
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
import webui


def png(size=(32,32),color=(50,60,70,128)):
    b=io.BytesIO(); Image.new('RGBA',size,color).save(b,format='PNG'); return b.getvalue()


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.patcher=patch.object(webui,'RUN_ROOT',self.root); self.patcher.start()
        with webui.jobs_lock: webui.jobs.clear()
        self.client=TestClient(webui.app)
    def tearDown(self):
        for job in list(webui.jobs.values()):
            with job.lock:
                if job.process and job.process.poll() is None: job.process.kill()
        self.client.close(); self.patcher.stop(); self.temp.cleanup()
    def test_home_and_examples(self):
        self.assertIn('Generate 3D model',self.client.get('/').text)
        self.assertIn('Vision2Model',self.client.get('/').text)
        self.assertEqual(self.client.get('/api/health').json()['name'],'Vision2Model')
        self.assertEqual(self.client.get('/assets/viewer.js').status_code,200)
        self.assertEqual(len(self.client.get('/api/examples').json()),5)
        self.assertFalse(self.client.get('/api/health').json()['prompt_conditioning'])
        self.assertEqual(self.client.get('/api/examples/real-bracket/image').status_code,200)
    def test_bad_requests(self):
        self.assertEqual(self.client.post('/api/jobs').status_code,422)
        self.assertEqual(self.client.post('/api/jobs',data={'example':'missing'}).status_code,404)
        self.assertEqual(self.client.post('/api/jobs',data={'example':'real-bracket','vram_gib':99}).status_code,422)
        self.assertEqual(self.client.post('/api/jobs',files={'image':('a.png',png()),'mask':('m.png',png((10,10)))}).status_code,422)
        self.assertEqual(self.client.post('/api/jobs',files={'image':('a.png',b'bad')}).status_code,400)
        self.assertEqual(self.client.post('/api/jobs',headers={'Origin':'https://example.com'}).status_code,403)
        self.assertEqual(self.client.get('/api/jobs/nope').status_code,404)
    def test_upload_alpha_and_prompt_metadata(self):
        with patch.object(webui,'run_job') as worker:
            r=self.client.post('/api/jobs',files={'image':('a.png',png())},data={'prompt':'test'})
            self.assertEqual(r.status_code,202); jid=r.json()['id']; job=webui.jobs[jid]
            with Image.open(job.folder/'input.png') as im: self.assertEqual(im.getpixel((0,0))[3],128)
            self.assertFalse(json.loads((job.folder/'request.json').read_text())['prompt_applied'])
            self.assertEqual(self.client.get(f'/api/jobs/{jid}/bundle').status_code,409)
            self.assertEqual(self.client.post(f'/api/jobs/{jid}/cancel').json()['status'],'cancelled')
            self.assertEqual(self.client.get(f'/api/jobs/{jid}/bundle').status_code,200)
    def test_example_mask_toggle(self):
        with patch.object(webui,'run_job'):
            for enabled in (True,False):
                r=self.client.post('/api/jobs',data={'example':'real-bracket','use_example_mask':str(enabled).lower()})
                self.assertEqual(r.status_code,202); j=webui.jobs[r.json()['id']]
                self.assertEqual((j.folder/'mask.png').exists(),enabled)
    def test_real_subprocess_exports_and_bundle(self):
        job=webui.Job('fixture',self.root/'fixture'); job.folder.mkdir(); webui.jobs[job.id]=job
        # Exercise real subprocess supervision and genuine CPU mesh export/reimport, not CUDA.
        script='''import sys,json,trimesh\nfrom pathlib import Path\nfrom mesh_utils import export_mesh,validate_mesh\np=Path(sys.argv[1]);p.mkdir();print("--- mesh_validation ---",flush=True);m=trimesh.creation.box();print("--- export_and_reimport ---",flush=True);r={"status":"exported_ungraded","geometry":validate_mesh(m),"exports":export_mesh(m,p)};(p/"metrics.json").write_text(json.dumps(r))'''
        webui.run_job(job,[sys.executable,'-u','-c',script,str(job.output)])
        s=self.client.get('/api/jobs/fixture').json(); self.assertEqual(s['status'],'complete'); self.assertTrue(s['validated_exports']); self.assertEqual(s['progress'],100)
        self.assertEqual(self.client.get('/api/jobs/fixture/files/model.glb').content[:4],b'glTF')
        self.assertEqual(self.client.get('/api/jobs/fixture/files/secret.txt').status_code,404)
        z=self.client.get('/api/jobs/fixture/bundle'); self.assertEqual(z.status_code,200)
        with zipfile.ZipFile(io.BytesIO(z.content)) as f: self.assertIn('result/model.glb',f.namelist()); self.assertIn('web_status.json',f.namelist())
    def test_failed_partial_not_downloadable(self):
        job=webui.Job('failed',self.root/'failed'); job.output.mkdir(parents=True); webui.jobs[job.id]=job
        (job.output/'model.glb').write_bytes(b'partial'); job.status='failed'
        self.assertFalse(webui.state(job)['validated_exports']); self.assertEqual(self.client.get('/api/jobs/failed/files/model.glb').status_code,404)
        with zipfile.ZipFile(io.BytesIO(self.client.get('/api/jobs/failed/bundle').content)) as z: self.assertIn('result/model.glb',z.namelist())
    def test_timeout(self):
        job=webui.Job('timeout',self.root/'timeout'); job.folder.mkdir()
        with patch.object(webui,'HARD_LIMIT',0.15): webui.run_job(job,[sys.executable,'-c','import time; time.sleep(10)'])
        self.assertEqual(job.status,'timed_out'); self.assertIsNone(job.process)
