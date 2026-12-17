"""Vision2Model v0.8.1 standalone, offline shape reconstruction."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
DEFAULT_SOURCE=ROOT/'vendor'/'Hunyuan3D-2.1'
DEFAULT_MODEL=ROOT/'models'/'Hunyuan3D-2.1'/'hunyuan3d-dit-v2-1'


class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,s):
        for stream in self.streams: stream.write(s); stream.flush()
        return len(s)
    def flush(self):
        for stream in self.streams: stream.flush()
    def isatty(self): return False


def load_runtime(args):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    source=Path(args.source).resolve()
    model=Path(args.model_dir).resolve()
    if not (source/'hy3dshape'/'hy3dshape'/'pipelines.py').is_file():
        raise FileNotFoundError(f'Upstream code missing: {source}. Run setup.cmd.')
    for n in ('config.yaml','model.fp16.ckpt'):
        if not (model/n).is_file(): raise FileNotFoundError(f'Missing {model/n}. Run download_weights.py.')
    sys.path.insert(0,str(source/'hy3dshape'))
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable. Check NVIDIA driver and CUDA Torch wheel.')
    free,total=torch.cuda.mem_get_info(0)
    try: commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit='unknown'
    info={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
          'total_gpu_gib':total/2**30,'free_gpu_gib_at_start':free/2**30,'upstream_commit':commit,
          'source':str(source),'model_dir':str(model),'checkpoint':'model.fp16.ckpt'}
    print(json.dumps(info,indent=2),flush=True)
    return torch,Hunyuan3DDiTFlowMatchingPipeline,info


def run(args,out):
    from mesh_utils import prepare_image,validate_mesh,export_mesh,render_review
    start=time.perf_counter(); report={'version':'0.8.1-vision2model','status':'running','visual_accuracy':'ungraded','seed':args.seed,'steps':args.steps,'octree_resolution':args.resolution,'num_chunks':args.chunks,'guidance_scale':args.guidance,'requested_allocator_limit_gib':args.vram_gib,'timings_seconds':{}}
    def save(): (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    def stage(name,fn):
        print(f'--- {name} ---',flush=True); t=time.perf_counter()
        try: return fn()
        finally: report['timings_seconds'][name]=round(time.perf_counter()-t,3); save()
    try:
        image=stage('image_preparation',lambda:prepare_image(args.image,args.mask))
        image.save(out/'input.png'); shutil.copy2(args.image,out/('original'+Path(args.image).suffix))
        if args.mask: shutil.copy2(args.mask,out/'provided_mask.png')
        report['input_mode']='provided_mask' if args.mask else ('alpha' if image.getchannel('A').getextrema()[0]<255 else 'raw')
        torch,cls,info=stage('runtime_preflight',lambda:load_runtime(args)); report['runtime']=info
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.vram_gib*2**30/total),0)
        torch.cuda.reset_peak_memory_stats(0)
        model=Path(args.model_dir).resolve()
        def load():
            return cls.from_single_file(str(model/'model.fp16.ckpt'),str(model/'config.yaml'),device='cuda',dtype=torch.float16,use_safetensors=False)
        pipe=stage('model_loading',load)
        def generate():
            g=torch.Generator(device='cuda').manual_seed(args.seed)
            result=pipe(image=image,num_inference_steps=args.steps,guidance_scale=args.guidance,generator=g,octree_resolution=args.resolution,num_chunks=args.chunks,mc_algo='mc',output_type='trimesh')
            torch.cuda.synchronize(); return result[0]
        mesh=stage('shape_generation',generate)
        report['peak_torch_allocated_gib']=torch.cuda.max_memory_allocated(0)/2**30
        report['peak_torch_reserved_gib']=torch.cuda.max_memory_reserved(0)/2**30
        del pipe; torch.cuda.empty_cache()
        report['geometry']=stage('mesh_validation',lambda:validate_mesh(mesh))
        report['exports']=stage('export_and_reimport',lambda:export_mesh(mesh,out))
        report['status']='exported_ungraded'; save()
        if not args.no_preview:
            try: report['preview']=stage('preview',lambda:render_review(mesh,out))
            except Exception as exc:
                report['preview_error']=str(exc); traceback.print_exc()
        print('Exported model.glb, model.obj, model.stl. Visual accuracy is not yet graded.',flush=True)
        return 0
    except Exception as exc:
        report['status']='failed'; report['error_type']=type(exc).__name__; report['error']=str(exc)
        if 'torch' in locals() and torch.cuda.is_available():
            report['peak_torch_allocated_gib']=torch.cuda.max_memory_allocated(0)/2**30
            report['peak_torch_reserved_gib']=torch.cuda.max_memory_reserved(0)/2**30
        traceback.print_exc(); return 1
    finally:
        report['total_seconds']=round(time.perf_counter()-start,3); save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--doctor',action='store_true'); p.add_argument('--image'); p.add_argument('--mask'); p.add_argument('--out')
    p.add_argument('--source',default=str(DEFAULT_SOURCE)); p.add_argument('--model-dir',default=str(DEFAULT_MODEL))
    p.add_argument('--seed',type=int,default=42); p.add_argument('--steps',type=int,default=30)
    p.add_argument('--resolution',type=int,default=256); p.add_argument('--chunks',type=int,default=4000)
    p.add_argument('--guidance',type=float,default=5.); p.add_argument('--vram-gib',type=float,default=11.5)
    p.add_argument('--no-preview',action='store_true')
    args=p.parse_args()
    if args.doctor:
        try:
            import mesh_utils
            load_runtime(args); print('Doctor: imports, weights and CUDA OK. Full inference not tested.'); return 0
        except Exception: traceback.print_exc(); return 1
    if not args.image or not args.out: p.error('--image and --out are required')
    if not 1<=args.steps<=150 or not 64<=args.resolution<=512 or args.chunks<1 or args.vram_gib<=0: p.error('Invalid inference settings')
    if not Path(args.image).is_file() or (args.mask and not Path(args.mask).is_file()): p.error('Image or mask not found')
    out=Path(args.out).resolve()
    try: out.mkdir(parents=True,exist_ok=False)
    except FileExistsError: p.error(f'Output already exists: {out}; choose a new folder')
    with (out/'generation.log').open('w',encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            return run(args,out)


if __name__=='__main__': sys.exit(main())
