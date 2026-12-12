# CIOMS Form I 離線批次擷取工具 (Windows)

專為藥物安全監視（Pharmacovigilance）工作流程設計的 **100% 離線 Windows 桌面應用程式**，支援批次讀取多個 PDF 檔案，自動辨識每份 PDF 中的 **CIOMS Form I** 頁面，並擷取四個核心欄位匯出為格式化的 Excel（`.xlsx`）報表。

---

## 核心功能

1. **自動偵測 CIOMS Form I 頁面**
   - 支援多頁 PDF（例如：封面頁 + CIOMS Form I + 後續敘述頁／檢驗報告），自動定位包含 Section IV（Manufacturer Information）的頁面。
2. **精準擷取 4 個關鍵欄位**
   - `24b. MFR Control No.`
   - `24c. Date Received by Manufacturer`
   - `Date of This Report`
   - `25a. Report Type`：自動辨識 `Initial` 或 `Follow-up`，若 Follow-up 旁附有編號（如 `FOLLOWUP 2`、`FOLLOW-UP #3`、`FOLLOW-UP (12)`），會自動標準化輸出為 `Follow-up 2`、`Follow-up 3`、`Follow-up 12`。
3. **多元版面與特殊格式支援**
   - 結構化文字 PDF（優先直接解析文字層與向量表格框線，速度極快）。
   - 不同藥廠／系統變體（Oracle Argus、Veeva Vault、無框線表格、直列 Key-Value 版面、`[X]` / `☑` 文字勾選、向量打勾／塗黑方框）。
   - 可填寫式 PDF 表單（AcroForm 文字欄與核取方塊）。
   - **掃描檔／圖片型 PDF**：內建完全離線的 `RapidOCR (ONNX)` 引擎，無需安裝 Tesseract 或連線網路；並支援自動偵測與轉正 90°／180°／270° 旋轉掃描頁。
   - **混合型 PDF**：若文字層內欄位空白但影像偵測到印記，自動針對該欄位執行局部 OCR。
4. **雙工作表 Excel 報表與例外控管**
   - **工作表 1 (`Extracted Data`)**：檔名 + 4 個指定欄位 + CIOMS 頁碼 + 擷取方式（Text / AcroForm / OCR）+ 處理狀態（`OK` / `Needs Review` / `Unhandled`）+ 備註；編號與日期一律保留純文字格式（`@`），避免 Excel 誤改前導零或日期格式。
   - **工作表 2 (`Needs Review & Unhandled`)**：集中列出所有無法處理（如加密、損毀、空白、非 CIOMS 文件）或欄位缺漏／勾選模糊的檔名、完整路徑與原因，方便快速人工覆核。

---

## 如何在 Windows 取得與使用 `.exe`（免安裝 Python）

### 方法一：由 GitHub Actions 自動建置（推薦）
1. 將本專案推送至您的 GitHub 儲存庫。
2. GitHub Actions（`.github/workflows/build-windows-exe.yml`）會自動在 `windows-latest` 環境執行所有測試、編譯單一獨立執行檔 `CIOMS_Extractor.exe` 並進行實機冒煙測試。
3. 前往 GitHub 儲存庫的 **Actions** 頁籤 → 點選最新的 **Build Windows Offline EXE** → 下載 **Artifacts** 中的 `CIOMS_Extractor-windows-x64` 壓縮檔並解壓即可。
4. 若推送版本標籤（例如 `git tag v1.0.0 && git push origin v1.0.0`），會自動建立 GitHub Release 並附上 `CIOMS_Extractor.exe`。
5. 在離線 Windows 電腦直接雙擊 `CIOMS_Extractor.exe` 即可開啟圖形介面使用！

### 方法二：命令列批次模式（支援自動化腳本）
`CIOMS_Extractor.exe`（或 `python main.py`）也支援命令列參數：
```powershell
CIOMS_Extractor.exe --input "C:\Path\To\PDF_Folder" --output "C:\Path\To\CIOMS_Result.xlsx"
```
可用參數：
- `-i, --input`：一個或多個 PDF 檔案或資料夾路徑。
- `-o, --output`：輸出 Excel（`.xlsx`）檔案路徑。
- `--no-recursive`：不遞迴掃描子資料夾。
- `--no-ocr`：停用掃描檔 OCR 備援。

### 方法三：於 Windows 本機自行編譯
若您的 Windows 電腦已安裝 Python 3.11+，直接雙擊 `build_windows.bat` 即可自動安裝套件、執行測試並於 `dist\CIOMS_Extractor.exe` 產出獨立執行檔。

---

## 開發與測試

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -v tests/test_extraction.py
```
