# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building a standalone, 100% offline Windows executable."""

from PyInstaller.utils.hooks import collect_all

rapidocr_datas, rapidocr_binaries, rapidocr_hidden = collect_all("rapidocr_onnxruntime")
onnx_datas, onnx_binaries, onnx_hidden = collect_all("onnxruntime")
pymupdf_datas, pymupdf_binaries, pymupdf_hidden = collect_all("pymupdf")

datas = rapidocr_datas + onnx_datas + pymupdf_datas
binaries = rapidocr_binaries + onnx_binaries + pymupdf_binaries
hiddenimports = (
    rapidocr_hidden
    + onnx_hidden
    + pymupdf_hidden
    + [
        "openpyxl",
        "openpyxl.cell._writer",
        "cv2",
        "numpy",
        "PIL",
        "pyclipper",
        "shapely",
        "yaml",
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
    ]
)

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "scipy", "pandas", "torch", "tensorflow"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="CIOMS_Extractor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
