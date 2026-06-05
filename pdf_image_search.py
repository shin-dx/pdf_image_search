"""
PDF 画像検索ツール（テンプレートマッチング）ver1.0
・テンプレートPDFの指定ページを切り出してお手本画像を作成
・指定フォルダのPDFを全ページ画像変換しマッチング
・類似度スコアが閾値以上のページを一覧表示・PDF出力
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
from pathlib import Path
from datetime import datetime
import io
import os

import fitz          # PyMuPDF
import cv2
import numpy as np
from PIL import Image, ImageTk
from pypdf import PdfReader, PdfWriter


# ========== 画像変換ユーティリティ ==========

def pdf_page_to_pil(pdf_path: Path, page_num: int, dpi: int = 150) -> Image.Image:
    doc = fitz.open(str(pdf_path))
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = doc[page_num].get_pixmap(matrix=mat, alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    doc.close()
    return img


def pil_to_gray_cv2(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)


def pil_to_tk(img: Image.Image, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """PIL画像をtkinter表示用にリサイズ"""
    img.thumbnail((max_w, max_h), Image.LANCZOS)
    return ImageTk.PhotoImage(img)


def match_score(template_gray: np.ndarray,
                target_gray: np.ndarray) -> tuple[float, tuple[int, int]]:
    """
    テンプレートマッチング。
    テンプレートがターゲットより大きい場合は縮小して対応。
    戻り値: (スコア 0.0〜1.0, 最良一致位置)
    """
    th, tw = template_gray.shape
    hh, hw = target_gray.shape

    # テンプレートがターゲットより大きい場合は縮小
    if tw > hw or th > hh:
        scale = min(hw / tw, hh / th) * 0.98
        new_w = max(1, int(tw * scale))
        new_h = max(1, int(th * scale))
        tmpl  = cv2.resize(template_gray, (new_w, new_h))
    else:
        tmpl = template_gray

    result = cv2.matchTemplate(target_gray, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return float(max_val), max_loc


def find_pdfs(root: Path, recursive: bool) -> list[Path]:
    return sorted(root.rglob("*.pdf") if recursive else root.glob("*.pdf"))


# ========== メインアプリ ==========

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PDF 画像検索ツール（テンプレートマッチング）ver1.0")
        self.resizable(True, True)
        self.minsize(900, 720)

        # 状態変数
        self._template_img:  Image.Image | None = None   # お手本PIL画像
        self._template_gray: np.ndarray | None  = None   # グレースケール
        self._template_src:  str = ""                    # 説明テキスト
        self._results: list[dict] = []                   # 検索結果
        self._tmpl_pdf_path: Path | None = None
        self._tmpl_page_count: int = 0
        self._crop_rect: tuple[int,int,int,int] | None = None  # (x,y,w,h) px

        self._build_ui()

    # ── UI構築 ───────────────────────────────

    def _build_ui(self):
        pad = dict(padx=10, pady=4)

        # ノートブック（タブ）
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, **pad)
        self.nb = nb

        # ── タブ1: テンプレート設定 ──
        tab1 = ttk.Frame(nb)
        nb.add(tab1, text="  ① テンプレート設定  ")
        self._build_tab_template(tab1)

        # ── タブ2: 検索実行 ──
        tab2 = ttk.Frame(nb)
        nb.add(tab2, text="  ② 検索実行  ")
        self._build_tab_search(tab2)

        # ── タブ3: 結果一覧 ──
        tab3 = ttk.Frame(nb)
        nb.add(tab3, text="  ③ 結果一覧  ")
        self._build_tab_result(tab3)

    # ======== タブ1: テンプレート設定 ========

    def _build_tab_template(self, parent):
        pad = dict(padx=10, pady=4)

        # PDFファイル選択
        f1 = ttk.LabelFrame(parent, text=" テンプレートにするPDFを選択 ")
        f1.pack(fill="x", **pad)
        row = ttk.Frame(f1)
        row.pack(fill="x", padx=8, pady=6)
        self.tmpl_pdf_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.tmpl_pdf_var, width=55).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="参照…",
                   command=self._browse_tmpl_pdf).pack(side="left", padx=(6, 0))

        # ページ選択 + プレビュー
        f2 = ttk.LabelFrame(parent, text=" ページを選択してプレビュー ")
        f2.pack(fill="both", expand=True, **pad)

        ctrl_row = ttk.Frame(f2)
        ctrl_row.pack(fill="x", padx=8, pady=6)
        ttk.Label(ctrl_row, text="ページ番号:").pack(side="left")
        self.tmpl_page_var = tk.IntVar(value=1)
        self.tmpl_page_spin = ttk.Spinbox(
            ctrl_row, from_=1, to=999,
            textvariable=self.tmpl_page_var, width=6)
        self.tmpl_page_spin.pack(side="left", padx=4)
        self.page_total_lbl = ttk.Label(ctrl_row, text="/ ? ページ")
        self.page_total_lbl.pack(side="left", padx=4)

        ttk.Label(ctrl_row, text="   DPI:").pack(side="left")
        self.tmpl_dpi_var = tk.IntVar(value=150)
        ttk.Combobox(ctrl_row, textvariable=self.tmpl_dpi_var,
                     values=[72, 100, 150, 200, 300],
                     width=6, state="readonly").pack(side="left", padx=4)

        ttk.Button(ctrl_row, text="プレビュー更新",
                   command=self._update_preview).pack(side="left", padx=8)

        # 切り出し範囲
        crop_row = ttk.Frame(f2)
        crop_row.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(crop_row, text="切り出し範囲（空白=ページ全体）:").pack(side="left")
        for lbl, var_name in [("左%", "crop_l"), ("上%", "crop_t"),
                                ("右%", "crop_r"), ("下%", "crop_b")]:
            setattr(self, f"{var_name}_var", tk.IntVar(value=(0 if "l" in var_name or "t" in var_name else 100)))
            ttk.Label(crop_row, text=f"  {lbl}").pack(side="left")
            ttk.Spinbox(crop_row, from_=0, to=100,
                        textvariable=getattr(self, f"{var_name}_var"),
                        width=5).pack(side="left")
        ttk.Label(crop_row,
                  text="   例) 左0 上0 右50 下50 → 左上1/4",
                  foreground="#888").pack(side="left", padx=8)

        # プレビューキャンバス
        self.tmpl_canvas = tk.Canvas(f2, bg="#2d2d2d", cursor="crosshair")
        self.tmpl_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self._tmpl_tk_img = None  # GC防止

        # テンプレート確定ボタン
        btn_row = ttk.Frame(f2)
        btn_row.pack(fill="x", padx=8, pady=4)
        self.set_tmpl_btn = ttk.Button(
            btn_row, text="✅ このページをテンプレートに設定",
            command=self._set_template, width=32)
        self.set_tmpl_btn.pack(side="left")
        self.tmpl_status_lbl = ttk.Label(
            btn_row, text="テンプレート未設定",
            foreground="#f44747", font=("", 9, "bold"))
        self.tmpl_status_lbl.pack(side="left", padx=12)

    # ======== タブ2: 検索実行 ========

    def _build_tab_search(self, parent):
        pad = dict(padx=10, pady=4)

        # 検索フォルダ
        sf = ttk.LabelFrame(parent, text=" 検索対象フォルダ ")
        sf.pack(fill="x", **pad)
        self.search_dir_var = tk.StringVar(value=r"C:\検索対象フォルダ")
        row = ttk.Frame(sf)
        row.pack(fill="x", padx=8, pady=6)
        ttk.Entry(row, textvariable=self.search_dir_var, width=58).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="参照…",
                   command=lambda: self._browse_dir(self.search_dir_var)).pack(
            side="left", padx=(6, 0))

        # 出力フォルダ
        of = ttk.LabelFrame(parent, text=" ヒットページのPDF出力先フォルダ ")
        of.pack(fill="x", **pad)
        self.out_dir_var = tk.StringVar(value=r"C:\画像検索結果")
        row2 = ttk.Frame(of)
        row2.pack(fill="x", padx=8, pady=6)
        ttk.Entry(row2, textvariable=self.out_dir_var, width=58).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row2, text="参照…",
                   command=lambda: self._browse_dir(self.out_dir_var)).pack(
            side="left", padx=(6, 0))

        # 検索設定
        sf2 = ttk.LabelFrame(parent, text=" 検索設定 ")
        sf2.pack(fill="x", **pad)
        row3 = ttk.Frame(sf2)
        row3.pack(fill="x", padx=8, pady=6)

        ttk.Label(row3, text="類似度閾値:").pack(side="left")
        self.thresh_var = tk.DoubleVar(value=0.6)
        ttk.Spinbox(row3, from_=0.1, to=1.0, increment=0.05,
                    textvariable=self.thresh_var,
                    format="%.2f", width=7).pack(side="left", padx=4)
        ttk.Label(row3,
                  text="（0.0〜1.0  高いほど厳密  推奨: 0.55〜0.75）",
                  foreground="#888").pack(side="left", padx=4)

        row4 = ttk.Frame(sf2)
        row4.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(row4, text="検索時DPI:").pack(side="left")
        self.search_dpi_var = tk.IntVar(value=150)
        ttk.Combobox(row4, textvariable=self.search_dpi_var,
                     values=[72, 100, 150, 200],
                     width=6, state="readonly").pack(side="left", padx=4)
        ttk.Label(row4,
                  text="   ※ テンプレートと同じ値を推奨",
                  foreground="#888").pack(side="left", padx=4)

        self.sub_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row4, text="サブフォルダも検索",
                        variable=self.sub_var).pack(side="left", padx=16)

        cpu = os.cpu_count() or 4
        ttk.Label(row4, text="並列数:").pack(side="left", padx=(8, 0))
        self.workers_var = tk.IntVar(value=min(cpu, 4))
        ttk.Spinbox(row4, from_=1, to=16,
                    textvariable=self.workers_var, width=5).pack(
            side="left", padx=4)

        # ボタン
        bf = ttk.Frame(parent)
        bf.pack(fill="x", **pad)
        self.search_btn = ttk.Button(
            bf, text="🔍 検索実行", command=self._start_search, width=16)
        self.search_btn.pack(side="left", padx=4)
        ttk.Button(bf, text="ログをクリア",
                   command=self._clear_log, width=14).pack(side="left", padx=4)
        ttk.Button(bf, text="ログを保存",
                   command=self._save_log, width=14).pack(side="left", padx=4)

        # プログレス
        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(parent, variable=self.progress_var,
                        maximum=100).pack(fill="x", padx=10, pady=(4, 2))
        self.status_var = tk.StringVar(value="待機中")
        ttk.Label(parent, textvariable=self.status_var,
                  anchor="w").pack(fill="x", padx=12)

        # ログ
        lf = ttk.LabelFrame(parent, text=" 検索ログ ")
        lf.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(
            lf, state="disabled", font=("Consolas", 9),
            bg="#1e1e1e", fg="#d4d4d4")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)
        self.log_box.tag_config("hit",   foreground="#4ec94e")
        self.log_box.tag_config("miss",  foreground="#555555")
        self.log_box.tag_config("error", foreground="#f44747")
        self.log_box.tag_config("info",  foreground="#dcdcaa")
        self.log_box.tag_config("head",  foreground="#c586c0")

    # ======== タブ3: 結果一覧 ========

    def _build_tab_result(self, parent):
        pad = dict(padx=10, pady=4)

        # 操作バー
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill="x", **pad)
        self.export_btn = ttk.Button(
            ctrl, text="💾 ヒットページをPDF出力",
            command=self._export_pdf, state="disabled", width=24)
        self.export_btn.pack(side="left", padx=4)
        ttk.Label(ctrl, text="ソート:").pack(side="left", padx=(12, 2))
        self.sort_var = tk.StringVar(value="score_desc")
        sort_cb = ttk.Combobox(ctrl, textvariable=self.sort_var,
                               values=["score_desc", "score_asc",
                                       "file_asc", "page_asc"],
                               width=14, state="readonly")
        sort_cb.pack(side="left")
        sort_cb.bind("<<ComboboxSelected>>", lambda e: self._refresh_result_list())
        self.result_count_lbl = ttk.Label(ctrl, text="")
        self.result_count_lbl.pack(side="left", padx=12)

        # 結果リスト（左） + プレビュー（右）
        pane = ttk.PanedWindow(parent, orient="horizontal")
        pane.pack(fill="both", expand=True, **pad)

        # 左: Treeview
        left = ttk.Frame(pane)
        pane.add(left, weight=2)
        cols = ("score", "file", "page")
        self.tree = ttk.Treeview(left, columns=cols, show="headings",
                                 selectmode="browse")
        self.tree.heading("score", text="スコア", anchor="center")
        self.tree.heading("file",  text="PDFファイル名", anchor="w")
        self.tree.heading("page",  text="ページ", anchor="center")
        self.tree.column("score", width=70,  anchor="center")
        self.tree.column("file",  width=250, anchor="w")
        self.tree.column("page",  width=60,  anchor="center")
        vsb = ttk.Scrollbar(left, orient="vertical",
                            command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_result_select)
        # 色付け
        self.tree.tag_configure("high",   background="#1a3a1a")
        self.tree.tag_configure("medium", background="#2a2a1a")
        self.tree.tag_configure("low",    background="#1a1a1a")

        # 右: プレビュー
        right = ttk.Frame(pane)
        pane.add(right, weight=3)
        ttk.Label(right, text="選択ページのプレビュー",
                  font=("", 9)).pack(anchor="w", padx=4, pady=2)
        self.result_canvas = tk.Canvas(right, bg="#2d2d2d")
        self.result_canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self._result_tk_img = None

    # ── ヘルパー ─────────────────────────────

    def _browse_dir(self, var: tk.StringVar):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _browse_tmpl_pdf(self):
        path = filedialog.askopenfilename(
            title="テンプレートPDFを選択",
            filetypes=[("PDF", "*.pdf"), ("すべて", "*.*")])
        if not path:
            return
        self.tmpl_pdf_var.set(path)
        self._tmpl_pdf_path = Path(path)
        doc = fitz.open(path)
        self._tmpl_page_count = doc.page_count
        doc.close()
        self.tmpl_page_spin.configure(to=self._tmpl_page_count)
        self.page_total_lbl.configure(
            text=f"/ {self._tmpl_page_count} ページ")
        self.tmpl_page_var.set(1)
        self._update_preview()

    def _update_preview(self):
        if not self._tmpl_pdf_path:
            return
        page_num = self.tmpl_page_var.get() - 1
        dpi      = self.tmpl_dpi_var.get()
        try:
            img = pdf_page_to_pil(self._tmpl_pdf_path, page_num, dpi)
        except Exception as e:
            messagebox.showerror("エラー", str(e))
            return

        # 切り出し適用
        img = self._apply_crop(img)

        # キャンバスに表示
        cw = self.tmpl_canvas.winfo_width()  or 600
        ch = self.tmpl_canvas.winfo_height() or 400
        tk_img = pil_to_tk(img.copy(), cw, ch)
        self.tmpl_canvas.delete("all")
        self.tmpl_canvas.create_image(cw//2, ch//2,
                                      anchor="center", image=tk_img)
        self._tmpl_tk_img = tk_img  # GC防止

    def _apply_crop(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        l = int(w * self.crop_l_var.get() / 100)
        t = int(h * self.crop_t_var.get() / 100)
        r = int(w * self.crop_r_var.get() / 100)
        b = int(h * self.crop_b_var.get() / 100)
        if r <= l or b <= t:
            return img
        return img.crop((l, t, r, b))

    def _set_template(self):
        if not self._tmpl_pdf_path:
            messagebox.showwarning("未選択", "PDFファイルを選択してください。")
            return
        page_num = self.tmpl_page_var.get() - 1
        dpi      = self.tmpl_dpi_var.get()
        try:
            img = pdf_page_to_pil(self._tmpl_pdf_path, page_num, dpi)
            img = self._apply_crop(img)
            self._template_img  = img
            self._template_gray = pil_to_gray_cv2(img)
            fn  = self._tmpl_pdf_path.name
            pg  = page_num + 1
            self._template_src = f"{fn}  p.{pg}"
            self.tmpl_status_lbl.configure(
                text=f"✅ テンプレート設定済: {fn} p.{pg}  "
                     f"({img.width}×{img.height}px)",
                foreground="#4ec94e")
            # タブ2に切り替え
            self.nb.select(1)
        except Exception as e:
            messagebox.showerror("エラー", str(e))

    def _log(self, msg: str, tag: str = "info"):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n", tag)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        self._results = []
        self.export_btn.configure(state="disabled")

    def _save_log(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("テキストファイル", "*.txt")],
            initialfile=f"imgsearch_log_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if path:
            Path(path).write_text(
                self.log_box.get("1.0", "end"), encoding="utf-8")
            messagebox.showinfo("保存完了", f"{path}")

    # ── 検索実行 ─────────────────────────────

    def _start_search(self):
        if self._template_gray is None:
            messagebox.showwarning("テンプレート未設定",
                                   "タブ①でテンプレートを設定してください。")
            return
        root = Path(self.search_dir_var.get().strip())
        if not root.exists():
            messagebox.showerror("エラー", f"フォルダが見つかりません:\n{root}")
            return
        self.search_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self._results = []
        threading.Thread(target=self._run_search,
                         args=(root,), daemon=True).start()

    def _run_search(self, root: Path):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        thresh  = self.thresh_var.get()
        dpi     = self.search_dpi_var.get()
        workers = self.workers_var.get()
        tmpl_g  = self._template_gray

        pdfs  = find_pdfs(root, self.sub_var.get())
        total = len(pdfs)

        if not total:
            self._log("PDFが見つかりませんでした。", "error")
            self.search_btn.configure(state="normal")
            return

        self._log(f"{'='*58}", "head")
        self._log(f"検索開始: {datetime.now():%Y-%m-%d %H:%M:%S}", "info")
        self._log(f"テンプレート: {self._template_src}  "
                  f"({tmpl_g.shape[1]}×{tmpl_g.shape[0]}px)", "info")
        self._log(f"フォルダ: {root}", "info")
        self._log(f"対象PDF: {total}件  閾値: {thresh:.2f}  "
                  f"DPI: {dpi}  並列数: {workers}", "info")
        self._log(f"{'='*58}", "head")

        results   = []
        done      = 0
        hit_count = 0
        lock      = threading.Lock()

        def process_pdf(pdf_path: Path):
            """1PDFを全ページスキャン"""
            local_hits = []
            try:
                doc = fitz.open(str(pdf_path))
                for i in range(doc.page_count):
                    mat = fitz.Matrix(dpi / 72, dpi / 72)
                    pix = doc[i].get_pixmap(matrix=mat, alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8)
                    arr = arr.reshape(pix.height, pix.width, pix.n)
                    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                    score, loc = match_score(tmpl_g, gray)
                    local_hits.append({
                        "pdf":   pdf_path,
                        "page":  i,
                        "score": score,
                        "loc":   loc,
                    })
                doc.close()
            except Exception as e:
                local_hits.append({
                    "pdf": pdf_path, "page": -1,
                    "score": -1.0, "loc": (0, 0),
                    "error": str(e)
                })
            return local_hits

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_pdf, p): p for p in pdfs}
            for future in as_completed(futures):
                pdf_path = futures[future]
                with lock:
                    done += 1
                    current = done

                self.status_var.set(
                    f"検索中 {current}/{total}  {pdf_path.name}")
                self.progress_var.set(current / total * 100)
                self.update_idletasks()

                try:
                    page_hits = future.result()
                except Exception as e:
                    self._log(f"⚠ {pdf_path.name}  ({e})", "error")
                    continue

                file_hits = 0
                for h in page_hits:
                    if h.get("error"):
                        self._log(
                            f"⚠ {pdf_path.name}  ({h['error']})", "error")
                        continue
                    if h["score"] >= thresh:
                        results.append(h)
                        file_hits += 1
                        hit_count += 1

                if file_hits:
                    best = max(
                        (h for h in page_hits if h["score"] >= thresh),
                        key=lambda x: x["score"])
                    self._log(
                        f"● HIT  {pdf_path.name}  "
                        f"{file_hits}ページ  最高スコア: {best['score']:.3f}",
                        "hit")
                    for h in sorted(
                            (h for h in page_hits if h["score"] >= thresh),
                            key=lambda x: -x["score"]):
                        self._log(
                            f"       p.{h['page']+1:>3}  "
                            f"スコア: {h['score']:.3f}", "hit")
                else:
                    self._log(
                        f"  miss  {pdf_path.name}", "miss")

        self._results = results
        self._log(f"{'='*58}", "head")
        self._log(
            f"完了: {total}件検索  ヒット {hit_count}ページ", "info")
        self._log(f"{'='*58}", "head")
        self.status_var.set(
            f"完了 — {total}件検索 / ヒット: {hit_count}ページ")
        self.search_btn.configure(state="normal")

        if results:
            self.export_btn.configure(state="normal")
            self._refresh_result_list()
            self.nb.select(2)  # 結果タブへ

    # ── 結果一覧 ─────────────────────────────

    def _refresh_result_list(self):
        sort = self.sort_var.get()
        data = list(self._results)
        if sort == "score_desc":
            data.sort(key=lambda x: -x["score"])
        elif sort == "score_asc":
            data.sort(key=lambda x: x["score"])
        elif sort == "file_asc":
            data.sort(key=lambda x: (x["pdf"].name, x["page"]))
        elif sort == "page_asc":
            data.sort(key=lambda x: (x["page"], x["pdf"].name))

        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(data):
            s = r["score"]
            tag = "high" if s >= 0.8 else ("medium" if s >= 0.65 else "low")
            self.tree.insert("", "end",
                             iid=str(i),
                             values=(f"{s:.3f}", r["pdf"].name, r["page"]+1),
                             tags=(tag,))
        self.result_count_lbl.configure(
            text=f"ヒット: {len(data)}ページ")

    def _on_result_select(self, event):
        sel = self.tree.selection()
        if not sel:
            return
        idx   = int(sel[0])
        items = sorted(self._results, key=lambda x: -x["score"])
        if self.sort_var.get() == "score_asc":
            items = sorted(self._results, key=lambda x: x["score"])
        elif self.sort_var.get() == "file_asc":
            items = sorted(self._results, key=lambda x: (x["pdf"].name, x["page"]))
        elif self.sort_var.get() == "page_asc":
            items = sorted(self._results, key=lambda x: (x["page"], x["pdf"].name))

        r = items[idx]
        try:
            dpi = self.search_dpi_var.get()
            img = pdf_page_to_pil(r["pdf"], r["page"], dpi)
            cw  = self.result_canvas.winfo_width()  or 500
            ch  = self.result_canvas.winfo_height() or 600
            tk_img = pil_to_tk(img, cw, ch)
            self.result_canvas.delete("all")
            self.result_canvas.create_image(
                cw//2, ch//2, anchor="center", image=tk_img)
            self._result_tk_img = tk_img
        except Exception as e:
            self.result_canvas.delete("all")
            self.result_canvas.create_text(
                100, 50, text=str(e), fill="red")

    # ── PDF出力 ──────────────────────────────

    def _export_pdf(self):
        if not self._results:
            return
        out_dir = Path(self.out_dir_var.get().strip())
        out_name = f"画像検索結果_{datetime.now():%Y%m%d_%H%M%S}.pdf"
        save_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            initialdir=str(out_dir),
            initialfile=out_name)
        if not save_path:
            return

        # スコア順に並べて書き出し
        sorted_results = sorted(self._results, key=lambda x: -x["score"])
        writer = PdfWriter()
        ok = err = 0
        for r in sorted_results:
            try:
                reader = PdfReader(str(r["pdf"]))
                writer.add_page(reader.pages[r["page"]])
                ok += 1
            except Exception as e:
                err += 1

        try:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                writer.write(f)
            size_mb = Path(save_path).stat().st_size / 1024 / 1024
            messagebox.showinfo(
                "出力完了",
                f"{ok}ページをPDFに保存しました。\n\n"
                f"保存先: {save_path}\n"
                f"サイズ: {size_mb:.2f} MB")
        except Exception as e:
            messagebox.showerror("保存エラー", str(e))


if __name__ == "__main__":
    app = App()
    app.mainloop()
