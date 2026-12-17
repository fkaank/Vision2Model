@echo off
setlocal
cd /d "%~dp0"
where git >nul 2>&1 || (echo Git for Windows is required. & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || exit /b 1
)
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip setuptools wheel || exit /b 1
"%PY%" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
"%PY%" -m pip install -r requirements-shape.txt -r requirements-web.txt || exit /b 1
if not exist "vendor\Hunyuan3D-2.1\hy3dshape\hy3dshape\pipelines.py" (
    if not exist "vendor" mkdir "vendor"
    if not exist "vendor\Hunyuan3D-2.1\.git" git init "vendor\Hunyuan3D-2.1" || exit /b 1
    git -C "vendor\Hunyuan3D-2.1" fetch --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git 82920d643c0dc2f7bfd7255f45f62d386edfe60c || exit /b 1
    git -C "vendor\Hunyuan3D-2.1" checkout --detach FETCH_HEAD || exit /b 1
)
"%PY%" download_weights.py || exit /b 1
"%PY%" -m pip check || exit /b 1
"%PY%" generate_3d.py --doctor || exit /b 1
echo Vision2Model setup complete. Run start_vision2model_web.cmd.
