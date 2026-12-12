"""Windows-friendly offline desktop GUI for CIOMS Form I batch extraction."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .excel_exporter import export_results_to_excel
from .models import ExtractionResult, ExtractionStatus
from .processor import collect_pdf_files, process_batch

STRINGS = {
    "zh": {
        "title": f"CIOMS Form I 批次擷取工具 v{__version__} (離線版)",
        "subtitle": "自動辨識 CIOMS Form I 頁面並擷取 24b、24c、Date of This Report 與 25a Report Type（支援掃描檔離線 OCR）",
        "lang_btn": "Switch to English",
        "add_files": "加入 PDF 檔案...",
        "add_folder": "加入資料夾...",
        "remove_sel": "移除選取",
        "clear_all": "清空清單",
        "include_sub": "包含子資料夾",
        "enable_ocr": "掃描檔自動啟用離線 OCR 辨識",
        "queue_label": "待處理 PDF 檔案清單",
        "out_label": "輸出 Excel 檔案路徑：",
        "browse": "瀏覽...",
        "start": "開始批次擷取",
        "stop": "停止",
        "open_excel": "開啟 Excel",
        "open_folder": "開啟輸出資料夾",
        "ready": "就緒。請先加入 PDF 檔案或資料夾。",
        "processing": "處理中 ({idx}/{total})：{name}",
        "done": "完成！共 {total} 份：成功 {ok}、需人工覆核 {review}、無法處理 {fail}",
        "stopped": "已中止（已處理 {done}/{total} 份）。已匯出目前結果。",
        "no_files_warn": "請先加入至少一個 PDF 檔案。",
        "no_out_warn": "請指定輸出的 Excel (.xlsx) 檔案路徑。",
        "export_err": "匯出 Excel 失敗（請確認檔案未被 Excel 開啟鎖定）：\n{err}",
        "results_label": "擷取結果即時預覽",
        "summary_fmt": "總計: {total}   |   成功: {ok}   |   需覆核: {review}   |   無法處理: {fail}",
    },
    "en": {
        "title": f"CIOMS Form I Batch Extractor v{__version__} (Offline)",
        "subtitle": "Auto-detect CIOMS Form I page and extract 24b, 24c, Date of This Report & 25a Report Type (with offline OCR fallback)",
        "lang_btn": "切換為繁體中文",
        "add_files": "Add PDF Files...",
        "add_folder": "Add Folder...",
        "remove_sel": "Remove Selected",
        "clear_all": "Clear List",
        "include_sub": "Include subfolders",
        "enable_ocr": "Enable offline OCR fallback for scanned PDFs",
        "queue_label": "Queued PDF Files",
        "out_label": "Output Excel File:",
        "browse": "Browse...",
        "start": "Start Batch Extraction",
        "stop": "Stop",
        "open_excel": "Open Excel",
        "open_folder": "Open Folder",
        "ready": "Ready. Add PDF files or a folder to begin.",
        "processing": "Processing ({idx}/{total}): {name}",
        "done": "Done! Total {total}: OK {ok}, Needs Review {review}, Unhandled {fail}",
        "stopped": "Stopped ({done}/{total} processed). Partial results exported.",
        "no_files_warn": "Please add at least one PDF file first.",
        "no_out_warn": "Please choose an output Excel (.xlsx) file path.",
        "export_err": "Failed to save Excel file (make sure it is not open in Excel):\n{err}",
        "results_label": "Extraction Results Preview",
        "summary_fmt": "Total: {total}   |   OK: {ok}   |   Needs Review: {review}   |   Unhandled: {fail}",
    },
}


def _enable_windows_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                import ctypes

                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _open_path_in_os(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class CIOMSExtractorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.lang = "zh"
        self.pdf_files: list[Path] = []
        self.results: list[ExtractionResult] = []
        self._cancel_flag = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._ui_queue: queue.Queue = queue.Queue()
        self._last_excel_path: Path | None = None

        self.include_subfolders_var = tk.BooleanVar(value=True)
        self.enable_ocr_var = tk.BooleanVar(value=True)
        self.output_path_var = tk.StringVar(value="")

        self._setup_styles()
        self._build_ui()
        self._apply_language()
        self.root.after(100, self._poll_queue)

    def _setup_styles(self) -> None:
        self.root.geometry("1120x740")
        self.root.minsize(920, 620)
        style = ttk.Style(self.root)
        available = style.theme_names()
        for preferred in ("vista", "xpnative", "clam", "default"):
            if preferred in available:
                style.theme_use(preferred)
                break
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#4B5563")
        style.configure("Summary.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 6))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header row
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 10))

        header_left = ttk.Frame(header)
        header_left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lbl_title = ttk.Label(header_left, style="Title.TLabel")
        self.lbl_title.pack(anchor=tk.W)
        self.lbl_subtitle = ttk.Label(header_left, style="Sub.TLabel")
        self.lbl_subtitle.pack(anchor=tk.W, pady=(2, 0))

        self.btn_lang = ttk.Button(header, command=self._toggle_language)
        self.btn_lang.pack(side=tk.RIGHT, anchor=tk.N)

        # Input controls bar
        ctrl = ttk.Frame(outer)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        self.btn_add_files = ttk.Button(ctrl, command=self._on_add_files)
        self.btn_add_files.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_add_folder = ttk.Button(ctrl, command=self._on_add_folder)
        self.btn_add_folder.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_remove = ttk.Button(ctrl, command=self._on_remove_selected)
        self.btn_remove.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_clear = ttk.Button(ctrl, command=self._on_clear_all)
        self.btn_clear.pack(side=tk.LEFT, padx=(0, 14))

        self.chk_sub = ttk.Checkbutton(ctrl, variable=self.include_subfolders_var)
        self.chk_sub.pack(side=tk.LEFT, padx=(0, 14))

        self.chk_ocr = ttk.Checkbutton(ctrl, variable=self.enable_ocr_var)
        self.chk_ocr.pack(side=tk.LEFT)

        # Split pane: Top = File Queue, Bottom = Live Results Table
        paned = ttk.PanedWindow(outer, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # Top pane: queued files
        queue_frame = ttk.LabelFrame(paned, padding=6)
        self.queue_frame = queue_frame
        paned.add(queue_frame, weight=1)

        q_scroll = ttk.Scrollbar(queue_frame, orient=tk.VERTICAL)
        self.file_listbox = tk.Listbox(
            queue_frame,
            selectmode=tk.EXTENDED,
            height=6,
            yscrollcommand=q_scroll.set,
            font=("Consolas", 9),
        )
        q_scroll.config(command=self.file_listbox.yview)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        q_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Bottom pane: results table
        res_frame = ttk.LabelFrame(paned, padding=6)
        self.res_frame = res_frame
        paned.add(res_frame, weight=3)

        cols = ("file", "f24b", "f24c", "dor", "rtype", "page", "method", "status", "notes")
        self.tree = ttk.Treeview(res_frame, columns=cols, show="headings", height=12)
        headings = {
            "file": ("File Name", 190),
            "f24b": ("24b. MFR Control No.", 145),
            "f24c": ("24c. Date Received", 125),
            "dor": ("Date of This Report", 125),
            "rtype": ("25a. Report Type", 115),
            "page": ("Page", 50),
            "method": ("Method", 80),
            "status": ("Status", 95),
            "notes": ("Notes", 210),
        }
        for key, (label, width) in headings.items():
            self.tree.heading(key, text=label)
            anchor = tk.CENTER if key in ("page", "method", "status") else tk.W
            self.tree.column(key, width=width, minwidth=45, anchor=anchor)

        self.tree.tag_configure("OK", background="#E6F4EA", foreground="#137333")
        self.tree.tag_configure("Needs Review", background="#FEF7E0", foreground="#8A4B00")
        self.tree.tag_configure("Unhandled", background="#FCE8E6", foreground="#B31412")

        t_yscroll = ttk.Scrollbar(res_frame, orient=tk.VERTICAL, command=self.tree.yview)
        t_xscroll = ttk.Scrollbar(res_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=t_yscroll.set, xscrollcommand=t_xscroll.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        t_yscroll.grid(row=0, column=1, sticky="ns")
        t_xscroll.grid(row=1, column=0, sticky="ew")
        res_frame.rowconfigure(0, weight=1)
        res_frame.columnconfigure(0, weight=1)

        # Output path row
        out_row = ttk.Frame(outer)
        out_row.pack(fill=tk.X, pady=(0, 8))
        self.lbl_out = ttk.Label(out_row)
        self.lbl_out.pack(side=tk.LEFT, padx=(0, 8))
        self.entry_out = ttk.Entry(out_row, textvariable=self.output_path_var)
        self.entry_out.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.btn_browse_out = ttk.Button(out_row, command=self._on_browse_output)
        self.btn_browse_out.pack(side=tk.RIGHT)

        # Action + Progress row
        act_row = ttk.Frame(outer)
        act_row.pack(fill=tk.X, pady=(0, 6))

        self.btn_start = ttk.Button(act_row, style="Primary.TButton", command=self._on_start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_stop = ttk.Button(act_row, command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        self.btn_open_excel = ttk.Button(act_row, command=self._on_open_excel, state=tk.DISABLED)
        self.btn_open_excel.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_open_folder = ttk.Button(act_row, command=self._on_open_folder, state=tk.DISABLED)
        self.btn_open_folder.pack(side=tk.LEFT)

        self.lbl_summary = ttk.Label(act_row, style="Summary.TLabel")
        self.lbl_summary.pack(side=tk.RIGHT)

        # Progress bar + status bar
        self.progress = ttk.Progressbar(outer, orient=tk.HORIZONTAL, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 4))

        self.lbl_status = ttk.Label(outer, style="Sub.TLabel")
        self.lbl_status.pack(anchor=tk.W)

    def _t(self, key: str) -> str:
        return STRINGS[self.lang][key]

    def _apply_language(self) -> None:
        self.root.title(self._t("title"))
        self.lbl_title.config(text=self._t("title"))
        self.lbl_subtitle.config(text=self._t("subtitle"))
        self.btn_lang.config(text=self._t("lang_btn"))
        self.btn_add_files.config(text=self._t("add_files"))
        self.btn_add_folder.config(text=self._t("add_folder"))
        self.btn_remove.config(text=self._t("remove_sel"))
        self.btn_clear.config(text=self._t("clear_all"))
        self.chk_sub.config(text=self._t("include_sub"))
        self.chk_ocr.config(text=self._t("enable_ocr"))
        self.queue_frame.config(text=f"{self._t('queue_label')} ({len(self.pdf_files)})")
        self.res_frame.config(text=self._t("results_label"))
        self.lbl_out.config(text=self._t("out_label"))
        self.btn_browse_out.config(text=self._t("browse"))
        self.btn_start.config(text=self._t("start"))
        self.btn_stop.config(text=self._t("stop"))
        self.btn_open_excel.config(text=self._t("open_excel"))
        self.btn_open_folder.config(text=self._t("open_folder"))
        self._update_summary()
        if not self.results:
            self.lbl_status.config(text=self._t("ready"))

    def _toggle_language(self) -> None:
        self.lang = "en" if self.lang == "zh" else "zh"
        self._apply_language()

    def _suggest_default_output(self) -> None:
        if self.output_path_var.get().strip():
            return
        if self.pdf_files:
            base_dir = self.pdf_files[0].parent
        else:
            base_dir = Path.home()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path_var.set(str(base_dir / f"CIOMS_Extracted_{ts}.xlsx"))

    def _refresh_queue_ui(self) -> None:
        self.file_listbox.delete(0, tk.END)
        for p in self.pdf_files:
            self.file_listbox.insert(tk.END, str(p))
        self.queue_frame.config(text=f"{self._t('queue_label')} ({len(self.pdf_files)})")
        self._suggest_default_output()

    def _add_paths(self, paths: list[str]) -> None:
        new_pdfs = collect_pdf_files(paths, recursive=self.include_subfolders_var.get())
        existing = {str(p.resolve()).lower() for p in self.pdf_files}
        for p in new_pdfs:
            key = str(p.resolve()).lower()
            if key not in existing:
                existing.add(key)
                self.pdf_files.append(p)
        self._refresh_queue_ui()

    def _on_add_files(self) -> None:
        files = filedialog.askopenfilenames(
            title=self._t("add_files"),
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
        if files:
            self._add_paths(list(files))

    def _on_add_folder(self) -> None:
        folder = filedialog.askdirectory(title=self._t("add_folder"))
        if folder:
            self._add_paths([folder])

    def _on_remove_selected(self) -> None:
        indices = list(self.file_listbox.curselection())
        for idx in reversed(indices):
            del self.pdf_files[idx]
        self._refresh_queue_ui()

    def _on_clear_all(self) -> None:
        self.pdf_files.clear()
        self._refresh_queue_ui()

    def _on_browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title=self._t("out_label"),
            defaultextension=".xlsx",
            filetypes=[("Excel Workbook", "*.xlsx")],
        )
        if path:
            if not path.lower().endswith(".xlsx"):
                path += ".xlsx"
            self.output_path_var.set(path)

    def _set_running_state(self, running: bool) -> None:
        state_idle = tk.DISABLED if running else tk.NORMAL
        state_run = tk.NORMAL if running else tk.DISABLED
        for w in (
            self.btn_add_files,
            self.btn_add_folder,
            self.btn_remove,
            self.btn_clear,
            self.btn_browse_out,
            self.btn_start,
            self.chk_sub,
            self.chk_ocr,
        ):
            w.config(state=state_idle)
        self.btn_stop.config(state=state_run)
        if running:
            self.btn_open_excel.config(state=tk.DISABLED)
            self.btn_open_folder.config(state=tk.DISABLED)

    def _update_summary(self) -> None:
        ok = sum(1 for r in self.results if r.status == ExtractionStatus.OK)
        rev = sum(1 for r in self.results if r.status == ExtractionStatus.NEEDS_REVIEW)
        fail = sum(1 for r in self.results if r.status == ExtractionStatus.UNHANDLED)
        self.lbl_summary.config(
            text=self._t("summary_fmt").format(
                total=len(self.results), ok=ok, review=rev, fail=fail
            )
        )

    def _on_start(self) -> None:
        if not self.pdf_files:
            messagebox.showwarning(self._t("title"), self._t("no_files_warn"))
            return
        out_str = self.output_path_var.get().strip()
        if not out_str:
            self._suggest_default_output()
            out_str = self.output_path_var.get().strip()
        if not out_str:
            messagebox.showwarning(self._t("title"), self._t("no_out_warn"))
            return
        if not out_str.lower().endswith(".xlsx"):
            out_str += ".xlsx"
            self.output_path_var.set(out_str)

        # Reset preview
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.results.clear()
        self._update_summary()

        self.progress.config(maximum=len(self.pdf_files), value=0)
        self._cancel_flag.clear()
        self._set_running_state(True)

        files_snapshot = list(self.pdf_files)
        allow_ocr = self.enable_ocr_var.get()
        out_path = Path(out_str)

        def _worker() -> None:
            def _on_prog(idx: int, total: int, fname: str, res: ExtractionResult) -> None:
                self._ui_queue.put(("progress", idx, total, fname, res))

            batch_res = process_batch(
                files_snapshot,
                allow_ocr=allow_ocr,
                progress_callback=_on_prog,
                cancel_check=self._cancel_flag.is_set,
            )
            try:
                saved = export_results_to_excel(batch_res, out_path)
                self._ui_queue.put(("done", batch_res, saved, self._cancel_flag.is_set()))
            except Exception as exc:
                self._ui_queue.put(("export_error", batch_res, str(exc)))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_stop(self) -> None:
        self._cancel_flag.set()
        self.btn_stop.config(state=tk.DISABLED)

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self._ui_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, idx, total, fname, res = msg
                    self.results.append(res)
                    self.tree.insert(
                        "",
                        tk.END,
                        values=(
                            res.file_name,
                            res.mfr_control_no,
                            res.date_received,
                            res.date_of_report,
                            res.report_type,
                            res.cioms_page if res.cioms_page is not None else "",
                            res.method,
                            res.status.value,
                            res.reason_text,
                        ),
                        tags=(res.status.value,),
                    )
                    self.tree.yview_moveto(1.0)
                    self.progress.config(value=idx)
                    self.lbl_status.config(
                        text=self._t("processing").format(idx=idx, total=total, name=fname)
                    )
                    self._update_summary()
                elif kind == "done":
                    _, batch_res, saved_path, was_cancelled = msg
                    self._set_running_state(False)
                    self._last_excel_path = saved_path
                    self.btn_open_excel.config(state=tk.NORMAL)
                    self.btn_open_folder.config(state=tk.NORMAL)
                    ok = sum(1 for r in batch_res if r.status == ExtractionStatus.OK)
                    rev = sum(1 for r in batch_res if r.status == ExtractionStatus.NEEDS_REVIEW)
                    fail = sum(1 for r in batch_res if r.status == ExtractionStatus.UNHANDLED)
                    if was_cancelled:
                        self.lbl_status.config(
                            text=self._t("stopped").format(done=len(batch_res), total=len(self.pdf_files))
                        )
                    else:
                        self.lbl_status.config(
                            text=self._t("done").format(
                                total=len(batch_res), ok=ok, review=rev, fail=fail
                            )
                        )
                elif kind == "export_error":
                    _, _, err_text = msg
                    self._set_running_state(False)
                    messagebox.showerror(self._t("title"), self._t("export_err").format(err=err_text))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _on_open_excel(self) -> None:
        if self._last_excel_path and self._last_excel_path.exists():
            _open_path_in_os(self._last_excel_path)

    def _on_open_folder(self) -> None:
        if self._last_excel_path and self._last_excel_path.parent.exists():
            _open_path_in_os(self._last_excel_path.parent)


def launch_gui() -> None:
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    CIOMSExtractorApp(root)
    root.mainloop()
