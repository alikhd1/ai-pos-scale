@echo off
rem Builds the pastry recognition add-on for Adad: dist-ai\adad-pastry-ai\ and its setup.
rem Uses its own environment, .venv-ai, so neither PyTorch nor Qt can slip into it.
setlocal
cd /d "%~dp0"
if not exist .venv-ai\Scripts\python.exe (
    python -m venv .venv-ai || exit /b 1
    .venv-ai\Scripts\python -m pip install -q numpy opencv-python-headless onnxruntime pyinstaller || exit /b 1
)
if not exist models-ai\dinov2_vits14.onnx (
    python tools\export_onnx.py || exit /b 1
)
.venv-ai\Scripts\python -X utf8 tests\test_pastry_service.py || exit /b 1
.venv-ai\Scripts\python -m PyInstaller --noconfirm --clean --log-level WARN ^
    --name adad-pastry-ai --console --onedir ^
    --distpath dist-ai --workpath build-ai --specpath build-ai ^
    --add-data "%~dp0models-ai;models" ^
    --hidden-import onnx_engine ^
    --exclude-module torch --exclude-module tkinter --exclude-module PyQt5 --exclude-module PyQt6 ^
    --exclude-module PIL --exclude-module lxml --exclude-module cryptography ^
    pastry_service.py || exit /b 1
rem video decoding: this program only ever reads JPEG pictures
del /q dist-ai\adad-pastry-ai\_internal\cv2\opencv_videoio_ffmpeg*.dll 2>nul
.venv-ai\Scripts\python -X utf8 tests\test_pastry_service.py dist-ai\adad-pastry-ai\adad-pastry-ai.exe || exit /b 1
set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe
if exist "%ISCC%" (
    "%ISCC%" /Q installer\pastry-ai.iss || exit /b 1
) else (
    echo Inno Setup 6 not found: no setup file made.
)
echo DONE
