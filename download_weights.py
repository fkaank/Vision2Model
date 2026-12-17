"""Fetch only the official shape checkpoint; no paint models."""
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models' / 'Hunyuan3D-2.1'
REPO = 'tencent/Hunyuan3D-2.1'
# Both files were published in the same upstream directory revision.
REVISION = '07d6dc9694e0ea942683bf6e3e374887d9f5b054'
if __name__ == '__main__':
    for name in ('config.yaml', 'model.fp16.ckpt'):
        path = hf_hub_download(repo_id=REPO, filename=f'hunyuan3d-dit-v2-1/{name}', revision=REVISION, local_dir=MODEL_DIR)
        print(path, flush=True)
