"""Local mesh-first studio, adapted from the v0.7.5 FastAPI job interface."""
from __future__ import annotations
import argparse, io, json, math, re, subprocess, sys, threading, time, uuid, webbrowser, zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent
STATIC=ROOT/'web_static'; RUN_ROOT=ROOT/'outputs'/'web'
MAX_BYTES=18*1024*1024; MAX_PIXELS=30_000_000; MAX_EDGE=1600; HARD_LIMIT=600
FILES={'input.png','original.png','provided_mask.png','model.glb','model.obj','model.stl','preview.png','review_views.png','metrics.json','generation.log'}
MODELS={'model.glb','model.obj','model.stl'}
EXAMPLES={'real-bracket':('Real L-bracket','bracket.png','bracket_mask.png')}
for key,name,label in [('stick','B01_stick_table.png','B01 Stick'),('logo','B02_logo_profile.png','B02 Lightning logo'),('bracket','B03_l_bracket.png','B03 Synthetic bracket'),('chestplate','B05_chestplate.png','B05 Chestplate')]:
    mask=ROOT/'examples'/'reference_masks'/name
    EXAMPLES[key]=(label,'fixtures/'+name,'reference_masks/'+name if mask.is_file() else None)
STAGES={'image_preparation':(5,'Preparing image'), 'runtime_preflight':(12,'Checking local CUDA and weights'), 'model_loading':(22,'Loading Hunyuan3D 2.1'), 'shape_generation':(40,'Generating shape'), 'mesh_validation':(78,'Validating mesh'), 'export_and_reimport':(87,'Exporting and reimporting'), 'preview':(96,'Rendering review views')}
TERMINAL={'complete','failed','cancelled','timed_out'}

@dataclass
class Job:
    id:str
    folder:Path
    prompt:str=''
    status:str='queued'
    stage:str='Queued for exclusive GPU access'
    progress:int=0
    logs:list[str]=field(default_factory=list)
    error:str|None=None
    process:subprocess.Popen|None=None
    lock:threading.RLock=field(default_factory=threading.RLock,repr=False)
    @property
    def output(self): return self.folder/'result'

jobs={}; jobs_lock=threading.RLock(); gpu_lock=threading.Lock()
app=FastAPI(title='Vision2Model Mesh Studio',version='0.8.1',docs_url=None,redoc_url=None)
app.mount('/assets',StaticFiles(directory=STATIC),name='assets')

# Local browser only; reject cross-origin form submissions and unexpected Host headers.
@app.middleware('http')
async def local_only(request,call_next):
    from starlette.responses import JSONResponse
    host=request.headers.get('host','').split(':')[0]
    origin=request.headers.get('origin')
    if host not in {'127.0.0.1','localhost','testserver'} or (origin and origin not in {f'http://{request.headers.get("host")}',f'https://{request.headers.get("host")}'}):
        return JSONResponse({'detail':'Local studio only'},status_code=403)
    return await call_next(request)

def report(job):
    try: return json.loads((job.output/'metrics.json').read_text(encoding='utf-8'))
    except (OSError,ValueError): return {}

def validated(job):
    r=report(job)
    return r.get('status')=='exported_ungraded' and all(x in r.get('exports',{}) and (job.output/f'model.{x}').is_file() for x in ('glb','obj','stl'))

def public_files(job):
    if job.status not in TERMINAL or job.process is not None: return []
    return sorted(n for n in FILES if (job.output/n).is_file() and (n not in MODELS or validated(job)))

def state(job):
    with job.lock:
        return {'id':job.id,'status':job.status,'stage':job.stage,'progress':job.progress,'logs':job.logs[-400:], 'error':job.error,'files':public_files(job),'metrics':report(job),'validated_exports':validated(job) if job.status in TERMINAL and job.process is None else False,'stopping':job.status in TERMINAL and job.process is not None,'prompt':job.prompt,'output_folder':str(job.folder)}

def get(job_id):
    with jobs_lock: job=jobs.get(job_id)
    if not job: raise HTTPException(404,'Job not found')
    return job

def run_job(job,command):
    with gpu_lock:
        timer=None; expired=threading.Event()
        try:
            with job.lock:
                if job.status=='cancelled': return
                job.status='running'; job.stage='Starting shape worker'; job.progress=2
                proc=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                job.process=proc
            def stop():
                with job.lock:
                    if proc.poll() is None:
                        expired.set(); proc.kill()
            timer=threading.Timer(HARD_LIMIT,stop); timer.daemon=True; timer.start()
            with proc.stdout:
                for line in proc.stdout:
                    line=line.rstrip()
                    with job.lock:
                        job.logs.append(line); job.logs=job.logs[-400:]
                        m=re.fullmatch(r'--- (\w+) ---',line)
                        if m and m[1] in STAGES: job.progress,job.stage=STAGES[m[1]]
            code=proc.wait()
            with job.lock:
                if job.status=='cancelled': return
                if code==0 and validated(job): job.status='complete'; job.stage='Mesh exported — visually ungraded'; job.progress=100
                else:
                    job.status='timed_out' if expired.is_set() else 'failed'; job.stage='Time limit reached' if expired.is_set() else 'Run failed'
                    job.error='600-second generation limit reached; diagnostics retained.' if expired.is_set() else report(job).get('error') or '\n'.join(job.logs[-8:]) or f'Worker exited {code}'
        except Exception as exc:
            with job.lock:
                if job.status!='cancelled': job.status='failed'; job.stage='Worker failed'; job.error=str(exc)
        finally:
            if timer: timer.cancel()
            with job.lock:
                if job.process and job.process.poll() is None: job.process.kill(); job.process.wait()
                job.process=None

async def upload(file):
    if file is None or not file.filename: return None
    try:
        data=await file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES: raise HTTPException(413,'File exceeds 18 MB')
        return data
    finally: await file.close()

def decode(data,mask=False):
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>MAX_PIXELS: raise HTTPException(413,'Image exceeds pixel limit')
            return ImageOps.exif_transpose(im).convert('L' if mask else 'RGBA')
    except (OSError,ValueError,Image.DecompressionBombError) as exc: raise HTTPException(400,'Invalid image or mask') from exc

@app.get('/')
def index(): return FileResponse(STATIC/'index.html')

@app.get('/api/health')
def health():
    from generate_3d import DEFAULT_SOURCE,DEFAULT_MODEL
    installed=(DEFAULT_SOURCE/'hy3dshape'/'hy3dshape'/'pipelines.py').is_file() and all((DEFAULT_MODEL/n).is_file() for n in ('model.fp16.ckpt','config.yaml'))
    return {'name':'Vision2Model','version':'0.8.1','mode':'local mesh-only','weights_present':installed,'prompt_conditioning':False,'timeout_seconds':HARD_LIMIT}

@app.get('/api/examples')
def examples(): return [{'id':k,'label':v[0],'has_mask':bool(v[2])} for k,v in EXAMPLES.items() if (ROOT/'examples'/v[1]).is_file()]

@app.get('/api/examples/{key}/image')
def example_image(key:str):
    if key not in EXAMPLES: raise HTTPException(404,'Example not found')
    return FileResponse(ROOT/'examples'/EXAMPLES[key][1])

@app.post('/api/jobs',status_code=202)
async def create_job(image:UploadFile|None=File(None),mask:UploadFile|None=File(None),example:str=Form(''),use_example_mask:bool=Form(True),prompt:str=Form(''),seed:int=Form(42),steps:int=Form(30),resolution:int=Form(256),chunks:int=Form(4000),guidance:float=Form(5.),vram_gib:float=Form(11.5)):
    if len(prompt)>1000 or not (0<=seed<=2**32-1 and 1<=steps<=150 and 64<=resolution<=512 and 1<=chunks<=100000 and math.isfinite(guidance) and 0<=guidance<=30 and math.isfinite(vram_gib) and 0<vram_gib<=12): raise HTTPException(422,'Invalid generation settings')
    data=await upload(image); mask_data=await upload(mask)
    if example and example not in EXAMPLES: raise HTTPException(404,'Unknown example')
    if example and data is not None: raise HTTPException(422,'Choose an example or upload, not both')
    if data is None:
        if not example: raise HTTPException(422,'Choose an image')
        preset=EXAMPLES[example]; data=(ROOT/'examples'/preset[1]).read_bytes()
        if mask_data is None and use_example_mask and preset[2]: mask_data=(ROOT/'examples'/preset[2]).read_bytes()
    im=decode(data); alpha=decode(mask_data,True) if mask_data is not None else None
    if alpha is not None and alpha.size!=im.size: raise HTTPException(422,'Mask dimensions must match image')
    if alpha is not None and not alpha.getbbox(): raise HTTPException(422,'Mask is empty')
    im.thumbnail((MAX_EDGE,MAX_EDGE),Image.Resampling.LANCZOS)
    if alpha is not None: alpha=alpha.resize(im.size,Image.Resampling.NEAREST)
    if not (alpha if alpha is not None else im.getchannel('A')).getbbox(): raise HTTPException(422,'Empty image alpha')
    slug=re.sub(r'[^a-z0-9]+','-',prompt.lower()).strip('-')[:36] or example or 'model'
    jid=datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_'+slug+'-'+uuid.uuid4().hex[:8]
    folder=RUN_ROOT/jid; folder.mkdir(parents=True,exist_ok=False)
    im.save(folder/'input.png'); (folder/'request.json').write_text(json.dumps({'prompt':prompt,'prompt_applied':False,'seed':seed,'steps':steps,'resolution':resolution,'chunks':chunks,'guidance':guidance,'vram_gib':vram_gib,'example':example,'mask_used':alpha is not None},indent=2),encoding='utf-8')
    job=Job(jid,folder,prompt)
    cmd=[sys.executable,'-u',str(ROOT/'generate_3d.py'),'--image',str(folder/'input.png'),'--out',str(job.output),'--seed',str(seed),'--steps',str(steps),'--resolution',str(resolution),'--chunks',str(chunks),'--guidance',str(guidance),'--vram-gib',str(vram_gib)]
    if alpha is not None: alpha.save(folder/'mask.png'); cmd+=['--mask',str(folder/'mask.png')]
    with jobs_lock: jobs[jid]=job
    threading.Thread(target=run_job,args=(job,cmd),daemon=True).start()
    return {'id':jid,'status':'queued'}

@app.get('/api/jobs/{job_id}')
def job_status(job_id:str): return state(get(job_id))

@app.post('/api/jobs/{job_id}/cancel')
def cancel(job_id:str):
    job=get(job_id)
    with job.lock:
        if job.status not in TERMINAL:
            job.status='cancelled'; job.stage='Cancelled by user'
            if job.process and job.process.poll() is None: job.process.kill()
    return state(job)

@app.get('/api/jobs/{job_id}/files/{name}')
def file(job_id:str,name:str):
    job=get(job_id)
    with job.lock:
        if name not in public_files(job): raise HTTPException(404,'Artifact unavailable or not validated')
        path=job.output/name
    return FileResponse(path,filename=name if name in MODELS else None)

@app.get('/api/jobs/{job_id}/bundle')
def bundle(job_id:str):
    job=get(job_id)
    if job.status not in TERMINAL: raise HTTPException(409,'Wait for the worker to stop')
    # Build on disk, not in RAM; retain failed partial artifacts only inside diagnostic ZIP.
    with job.lock:
        if job.process is not None: raise HTTPException(409,'Worker is stopping; retry shortly')
        path=job.folder/'diagnostics.zip'
        if not path.exists():
            with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
                for p in job.folder.rglob('*'):
                    if p.is_file() and p!=path: z.write(p,p.relative_to(job.folder))
                z.writestr('web_status.json',json.dumps(state(job),indent=2))
    return FileResponse(path,filename=f'{job_id}.zip')

if __name__=='__main__':
    import uvicorn
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=7860); p.add_argument('--no-browser',action='store_true'); a=p.parse_args()
    if not a.no_browser: threading.Timer(1.2,lambda:webbrowser.open(f'http://127.0.0.1:{a.port}')).start()
    uvicorn.run(app,host='127.0.0.1',port=a.port)
