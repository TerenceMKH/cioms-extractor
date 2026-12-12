@echo off
setlocal
echo === CIOMS Form I Extractor - Local Windows EXE Build ===

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ is required to build locally.
    echo Tip: You can also download the prebuilt .exe from GitHub Actions without installing Python.
    pause
    exit /b 1
)

python -m venv .venv_build
call .venv_build\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

echo Running unit tests...
pytest -v tests\test_extraction.py
if errorlevel 1 (
    echo [ERROR] Tests failed. Aborting build.
    pause
    exit /b 1
)

echo Building standalone offline CIOMS_Extractor.exe...
pyinstaller --clean --noconfirm build_windows.spec
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo.
echo === Build Succeeded! ===
echo Standalone executable: dist\CIOMS_Extractor.exe
pause
