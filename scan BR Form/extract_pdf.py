import argparse
import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import warnings

import numpy as np
import pandas as pd

# PyTorch 在無 GPU 時的 pin_memory 警告可忽略
warnings.filterwarnings("ignore", message=".*pin_memory.*")
from pdf2image import convert_from_path
from pdf2image.pdf2image import pdfinfo_from_path
from tqdm import tqdm

# OCR 套件：預設使用 EasyOCR；若失敗可改用 pytesseract
import easyocr
import pytesseract
from PIL import Image


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_PDF_EXTS = {".pdf"}


@dataclass
class ParsedResult:
    """儲存單一文件解析結果。"""

    file_name: str
    method: str
    shareholder_name: Optional[str]
    marital_status_or_spouse: Optional[str]
    signature_type: Optional[str]
    raw_text_preview: str
    ocr_text_path: Optional[str] = None
    extraction_notes: Optional[str] = None
    error: Optional[str] = None
    shareholder_rows: Optional[List[Dict[str, str]]] = None


def setup_logger() -> None:
    """設定基本日誌，方便追蹤錯誤與流程。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def list_input_files(input_dir: Path) -> List[Path]:
    """列出資料夾內可支援的 PDF 與圖片檔案。"""
    files: List[Path] = []
    for p in input_dir.iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in SUPPORTED_PDF_EXTS or ext in SUPPORTED_IMAGE_EXTS:
            files.append(p)
    return sorted(files)


def preprocess_image_for_ocr(image: Image.Image, max_width: int = 0) -> Image.Image:
    """縮小過大圖片可明顯加快 OCR（預設 0 表示不縮放）。"""
    if max_width <= 0 or image.width <= max_width:
        return image
    ratio = max_width / float(image.width)
    new_size = (max_width, max(1, int(image.height * ratio)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def get_pdf_page_count(
    pdf_path: Path,
    poppler_path: Optional[str] = None,
    pdf_backend: str = "auto",
) -> int:
    """讀取 PDF 總頁數。"""
    if pdf_backend in ("auto", "pymupdf"):
        try:
            import fitz  # pymupdf

            with fitz.open(str(pdf_path)) as doc:
                return len(doc)
        except ImportError:
            if pdf_backend == "pymupdf":
                raise RuntimeError("請先安裝 pymupdf：pip install pymupdf") from None
        except Exception:
            if pdf_backend == "pymupdf":
                raise

    info = pdfinfo_from_path(
        str(pdf_path),
        poppler_path=poppler_path if poppler_path else None,
    )
    return int(info["Pages"])


def estimate_pages_to_process(
    file_path: Path,
    *,
    max_pages: Optional[int] = None,
    page_start: int = 1,
    poppler_path: Optional[str] = None,
    pdf_backend: str = "auto",
) -> int:
    """估算單檔將處理的頁數（供整體進度條加權用）。"""
    ext = file_path.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTS:
        return 1
    if ext in SUPPORTED_PDF_EXTS:
        try:
            total = get_pdf_page_count(
                file_path, poppler_path=poppler_path, pdf_backend=pdf_backend
            )
        except Exception:
            total = 1
        if page_start > 1:
            total = max(0, total - (page_start - 1))
        if max_pages and max_pages > 0:
            total = min(total, max_pages)
        return max(1, total)
    return 1


def convert_pdf_to_images_pymupdf(
    pdf_path: Path,
    dpi: int,
    max_pages: Optional[int],
    show_progress: bool,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> List[Image.Image]:
    """使用 PyMuPDF 轉圖（通常比 Poppler 更快）。"""
    import fitz  # pymupdf

    images: List[Image.Image] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    with fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        pages_to_process = total_pages
        if max_pages is not None and max_pages > 0:
            pages_to_process = min(total_pages, max_pages)

        page_numbers = range(pages_to_process)
        page_iter: Any = page_numbers
        if show_progress:
            page_iter = tqdm(page_numbers, desc="    PDF 轉圖", unit="頁", leave=False)

        for page_idx in page_iter:
            page_num = page_idx + 1
            if progress_callback:
                progress_callback("pdf", page_num, pages_to_process)
            if show_progress and hasattr(page_iter, "set_postfix"):
                page_iter.set_postfix(頁=f"{page_num}/{pages_to_process}")

            pix = doc[page_idx].get_pixmap(matrix=matrix, alpha=False)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))

    return images


def convert_pdf_to_images_poppler(
    pdf_path: Path,
    poppler_path: Optional[str] = None,
    dpi: int = 300,
    max_pages: Optional[int] = None,
    pdf_threads: int = 2,
    show_progress: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> List[Image.Image]:
    """使用 Poppler 逐頁轉圖。"""
    total_pages = get_pdf_page_count(pdf_path, poppler_path=poppler_path, pdf_backend="poppler")
    pages_to_process = total_pages
    if max_pages is not None and max_pages > 0:
        pages_to_process = min(total_pages, max_pages)

    poppler = poppler_path if poppler_path else None
    images: List[Image.Image] = []
    page_numbers = range(1, pages_to_process + 1)
    page_iter: Any = page_numbers
    if show_progress:
        page_iter = tqdm(page_numbers, desc="    PDF 轉圖", unit="頁", leave=False)

    for page_num in page_iter:
        if progress_callback:
            progress_callback("pdf", page_num, pages_to_process)
        if show_progress and hasattr(page_iter, "set_postfix"):
            page_iter.set_postfix(頁=f"{page_num}/{pages_to_process}")
        batch = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            first_page=page_num,
            last_page=page_num,
            poppler_path=poppler,
            thread_count=max(1, pdf_threads),
        )
        images.extend(batch)
    return images


def convert_pdf_to_images(
    pdf_path: Path,
    poppler_path: Optional[str] = None,
    dpi: int = 300,
    max_pages: Optional[int] = None,
    pdf_threads: int = 2,
    show_progress: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    pdf_backend: str = "auto",
) -> List[Image.Image]:
    """
    將 PDF 轉為圖片。pdf_backend=auto 時優先使用 PyMuPDF（較快），失敗再改用 Poppler。
    """
    if pdf_backend in ("auto", "pymupdf"):
        try:
            return convert_pdf_to_images_pymupdf(
                pdf_path=pdf_path,
                dpi=dpi,
                max_pages=max_pages,
                show_progress=show_progress,
                progress_callback=progress_callback,
            )
        except ImportError:
            if pdf_backend == "pymupdf":
                raise RuntimeError("請先安裝 pymupdf：pip install pymupdf") from None
        except Exception as e:
            if pdf_backend == "pymupdf":
                raise RuntimeError(f"PyMuPDF 轉圖失敗: {pdf_path.name} | {e}") from e
            logging.warning("PyMuPDF 轉圖失敗，改用 Poppler: %s", e)

    try:
        return convert_pdf_to_images_poppler(
            pdf_path=pdf_path,
            poppler_path=poppler_path,
            dpi=dpi,
            max_pages=max_pages,
            pdf_threads=pdf_threads,
            show_progress=show_progress,
            progress_callback=progress_callback,
        )
    except Exception as e:
        raise RuntimeError(f"PDF 轉圖失敗: {pdf_path.name} | {e}") from e


def _ocr_cache_key(file_path: Path, dpi: int, max_pages: Optional[int], max_width: int) -> str:
    stat = file_path.stat()
    raw = f"{file_path.resolve()}|{stat.st_size}|{stat.st_mtime}|dpi={dpi}|pages={max_pages}|w={max_width}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def load_ocr_cache(cache_dir: Path, cache_key: str) -> Optional[str]:
    cache_file = cache_dir / f"{cache_key}.txt"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    return None


def save_ocr_cache(cache_dir: Path, cache_key: str, text: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{cache_key}.txt").write_text(text, encoding="utf-8")


def extract_text_from_image_easyocr(image: Image.Image, reader: easyocr.Reader) -> str:
    """使用 EasyOCR 對單張圖片做 OCR。"""
    try:
        img_array = np.array(image.convert("RGB"))
        result = reader.readtext(img_array, detail=0, paragraph=True)
        return "\n".join(result).strip()
    except Exception as e:
        raise RuntimeError(f"EasyOCR 失敗: {e}") from e


def extract_text_from_image_tesseract(image: Image.Image, tesseract_cmd: Optional[str] = None) -> str:
    """使用 PyTesseract 做 OCR（繁中 + 英文）。"""
    try:
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        text = pytesseract.image_to_string(image, lang="chi_tra+eng")
        return text.strip()
    except Exception as e:
        raise RuntimeError(f"PyTesseract 失敗: {e}") from e


def split_merged_ocr_into_pages(merged: str) -> List[str]:
    """將合併 OCR 文本拆成逐頁列表（頁與頁之間以空行分隔）。"""
    if not merged.strip():
        return []
    return [p.strip() for p in merged.split("\n\n") if p.strip()]


def extract_page_texts_from_file(
    file_path: Path,
    ocr_engine: str,
    easyocr_reader: Optional[easyocr.Reader] = None,
    poppler_path: Optional[str] = None,
    tesseract_cmd: Optional[str] = None,
    show_progress: bool = True,
    dpi: int = 300,
    max_pages: Optional[int] = None,
    max_width: int = 0,
    pdf_threads: int = 2,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    pdf_backend: str = "auto",
    use_ocr_cache: bool = False,
    ocr_cache_dir: Optional[Path] = None,
) -> List[str]:
    """
    讀取單一檔案並回傳逐頁 OCR 文本列表。
    支援：PDF / 圖片。
    """
    ext = file_path.suffix.lower()
    all_pages_text: List[str] = []

    def _log(msg: str) -> None:
        if show_progress:
            tqdm.write(msg)
        else:
            logging.info(msg)

    if use_ocr_cache and ocr_cache_dir is not None:
        cache_key = _ocr_cache_key(file_path, dpi, max_pages, max_width)
        cached = load_ocr_cache(ocr_cache_dir, cache_key)
        if cached is not None:
            _log(f"  ⚡ 使用 OCR 快取（略過轉圖與辨識）: {file_path.name}")
            return split_merged_ocr_into_pages(cached)

    if ext in SUPPORTED_PDF_EXTS:
        try:
            total = get_pdf_page_count(
                file_path, poppler_path=poppler_path, pdf_backend=pdf_backend
            )
            if max_pages and max_pages > 0:
                _log(f"  → PDF 共 {total} 頁，將處理前 {min(total, max_pages)} 頁 (dpi={dpi})")
            else:
                _log(f"  → PDF 共 {total} 頁，開始逐頁轉圖 (dpi={dpi})，請耐心等候")
        except Exception:
            _log(f"  → PDF 轉圖中 (dpi={dpi}): {file_path.name}")
        images = convert_pdf_to_images(
            file_path,
            poppler_path=poppler_path,
            dpi=dpi,
            max_pages=max_pages,
            pdf_threads=pdf_threads,
            show_progress=show_progress,
            progress_callback=progress_callback,
            pdf_backend=pdf_backend,
        )
        _log(f"  → 轉圖完成，共 {len(images)} 頁，開始 OCR...")
        if ocr_engine == "easyocr":
            _log("  ⏳ CPU 模式：每頁 OCR 約 1～4 分鐘，請耐心等候（進度見下方 OCR 進度條）")
    elif ext in SUPPORTED_IMAGE_EXTS:
        images = [Image.open(file_path)]
        _log(f"  → 圖片 OCR: {file_path.name}")
    else:
        raise ValueError(f"不支援的檔案格式: {file_path.suffix}")

    total_pages = len(images)
    ocr_bar = None
    if show_progress:
        ocr_bar = tqdm(
            total=total_pages,
            desc="OCR 進度",
            unit="頁",
            leave=True,
            dynamic_ncols=True,
            mininterval=0.5,
        )

    for idx, img in enumerate(images, start=1):
        if progress_callback:
            progress_callback("ocr", idx, total_pages)
        _log(f"  ⏳ 正在 OCR 第 {idx}/{total_pages} 頁...")
        img = preprocess_image_for_ocr(img, max_width=max_width)
        try:
            t0 = time.perf_counter()
            if ocr_engine == "easyocr":
                if not easyocr_reader:
                    raise ValueError("easyocr_reader 未初始化。")
                page_text = extract_text_from_image_easyocr(img, easyocr_reader)
            elif ocr_engine == "tesseract":
                page_text = extract_text_from_image_tesseract(img, tesseract_cmd=tesseract_cmd)
            else:
                raise ValueError(f"未知 OCR 引擎: {ocr_engine}")
            elapsed = time.perf_counter() - t0
            _log(f"  ✓ 第 {idx}/{total_pages} 頁 OCR 完成（{elapsed:.1f} 秒）")
            if ocr_bar is not None:
                ocr_bar.update(1)
                ocr_bar.set_postfix(最近頁=f"{idx}/{total_pages}", 秒=f"{elapsed:.0f}")

            if not page_text.strip():
                _log(f"  ⚠ 空白頁面: {file_path.name} 第 {idx} 頁")
            all_pages_text.append(page_text)
        except Exception as e:
            logging.exception("OCR 頁面失敗: %s page=%d", file_path.name, idx)
            all_pages_text.append(f"[PAGE_{idx}_OCR_ERROR] {e}")
            if ocr_bar is not None:
                ocr_bar.update(1)

    if ocr_bar is not None:
        ocr_bar.close()

    merged = "\n\n".join(all_pages_text).strip()
    if use_ocr_cache and ocr_cache_dir is not None and merged:
        save_ocr_cache(ocr_cache_dir, _ocr_cache_key(file_path, dpi, max_pages, max_width), merged)
    return all_pages_text


def _merge_extracted(
    base: Dict[str, Optional[str]], extra: Dict[str, Optional[str]]
) -> Dict[str, Optional[str]]:
    """合併萃取結果，保留已有非空值。"""
    merged = dict(base)
    for key, val in extra.items():
        if val and not merged.get(key):
            merged[key] = val
    return merged


FIELD_KEYS = (
    "shareholder_name",
    "marital_status_or_spouse",
    "signature_type",
    "spouse_name",
)

EXCEL_COLUMN_ORDER = ("股東名字", "配偶狀況", "配偶名字", "簽名方式")


def page_text_has_shareholder_section(text: str) -> bool:
    """頁面是否含股東/婚姻/簽名方式等標籤（用於判斷是否為有效區塊頁）。"""
    return bool(
        re.search(
            r"股東\s*S[oó]c[ií]?[oa]?|婚姻狀況|Estado\s*civil|簽名方式|Forma\s+de\s+obrigar",
            text,
            flags=re.IGNORECASE,
        )
    )


def _shareholder_name_key(name: Optional[str]) -> str:
    if not name:
        return ""
    return re.sub(r"\s+", " ", name.strip().lower())


def extract_socio_quota_section_text(page_text: str) -> str:
    """擷取「股東及股 Sócio(s) e quota(s)」區段文字（不含後續轉股、修改章程等）。"""
    if not page_text.strip():
        return page_text
    m = re.search(
        r"股東及股\s*S[oó]c[ií]?[oa]?\(?s\)?\s*e\s*quota\(s\)\s*[:：]",
        page_text,
        flags=re.IGNORECASE,
    )
    if not m:
        return page_text
    chunk = page_text[m.start() :]
    end_m = re.search(
        r"\n\s*(?:行政管理\s*Administra|Administração\s*:|文件\s*Documentos|"
        r"登記官\s|備考索引|Cotas de referência|I\.\s*-{3,})",
        chunk,
        flags=re.IGNORECASE,
    )
    if end_m:
        chunk = chunk[: end_m.start()]
    return chunk


def count_numbered_shareholders(text: str) -> int:
    """統計「1) 股東 Sócio：」格式的人數。"""
    return len(
        list(
            re.finditer(
                r"\d+\)\s*股東\s*S[oó]c[ií]?[oa]?\s*[:：]",
                text,
                flags=re.IGNORECASE,
            )
        )
    )


def extract_signature_from_document_texts(page_texts: List[str]) -> Optional[str]:
    """從全文轉錄中取最後一條「簽名方式 Forma de obrigar」（通常在設立或章程頁）。"""
    found: List[str] = []
    for page_text in page_texts:
        for m in re.finditer(
            r"簽名方式\s*Forma\s+de\s+obrigar\s*[:：]\s*([^\n\r]+)",
            page_text,
            flags=re.IGNORECASE,
        ):
            sig = salvage_signature_text(m.group(1))
            if sig:
                found.append(sig)
    return found[-1] if found else None


def extract_shareholder_records_macau_br(text: str) -> List[Dict[str, Optional[str]]]:
    """
    依「股東 Sócio：」區塊拆分，每位股東一筆（含該區塊內的婚姻、簽名方式）。
    優先只認「1) 股東 Sócio：」編號清單，避免誤抓轉股頁的權利主體/義務主體。
    """
    if not text or not text.strip():
        return []

    numbered = list(
        re.finditer(
            r"\d+\)\s*股東\s*S[oó]c[ií]?[oa]?\s*[:：]",
            text,
            flags=re.IGNORECASE,
        )
    )
    block_starts = numbered if numbered else list(
        re.finditer(
            r"(?:\d+\)\s*)?股東\s*S[oó]c[ií]?[oa]?\s*[:：]",
            text,
            flags=re.IGNORECASE,
        )
    )
    records: List[Dict[str, Optional[str]]] = []

    for idx, match in enumerate(block_starts):
        start = match.start()
        end = block_starts[idx + 1].start() if idx + 1 < len(block_starts) else len(text)
        segment = text[start:end]
        if not re.search(r"股東\s*S[oó]c[ií]?[oa]?\s*[:：]", segment, re.IGNORECASE):
            continue
        name = extract_shareholder_names_macau_br(segment)
        if name and "；" in name:
            names = split_multi_field_values(name)
        elif name:
            names = [name]
        else:
            names = [None]

        marital = extract_marital_status_macau_br(segment)
        sig = extract_signature_type_macau_br(segment)
        spouse_raw = extract_spouse_name_macau_br(segment)
        maritals = split_multi_field_values(marital)
        sigs = split_multi_field_values(sig)
        spouses = split_multi_field_values(spouse_raw)

        for i, n in enumerate(names):
            m_val = clean_optional_field(maritals[i] if i < len(maritals) else None)
            s_val = clean_optional_field(spouses[i] if i < len(spouses) else None)
            if not s_val and len(spouses) == 1:
                s_val = clean_optional_field(spouses[0])
            records.append(
                {
                    "shareholder_name": clean_optional_field(n),
                    "marital_status_or_spouse": m_val,
                    "signature_type": clean_optional_field(sigs[i] if i < len(sigs) else None),
                    "spouse_name": s_val if is_married_marital_status(m_val) else None,
                }
            )

    if records:
        return _dedupe_records_keep_last(records)

    names = split_multi_field_values(extract_shareholder_names_macau_br(text))
    maritals = split_multi_field_values(extract_marital_status_macau_br(text))
    sigs = split_multi_field_values(extract_signature_type_macau_br(text))
    spouses = split_multi_field_values(extract_spouse_name_macau_br(text))
    if not names and not maritals and not sigs:
        return []

    row_count = len(names) if names else max(len(maritals), len(sigs), 1)
    for i in range(row_count):
        m_val = clean_optional_field(maritals[i] if i < len(maritals) else None)
        s_val = clean_optional_field(spouses[i] if i < len(spouses) else None)
        if not s_val and len(spouses) == 1:
            s_val = clean_optional_field(spouses[0])
        records.append(
            {
                "shareholder_name": clean_optional_field(names[i] if i < len(names) else None),
                "marital_status_or_spouse": m_val,
                "signature_type": clean_optional_field(sigs[i] if i < len(sigs) else None),
                "spouse_name": s_val if is_married_marital_status(m_val) else None,
            }
        )
    return _dedupe_records_keep_last(records)


def _dedupe_records_keep_last(
    records: List[Dict[str, Optional[str]]],
) -> List[Dict[str, Optional[str]]]:
    """同名股東保留靠後一筆；無姓名則保留。"""
    ordered: Dict[str, Dict[str, Optional[str]]] = {}
    anon: List[Dict[str, Optional[str]]] = []
    for rec in records:
        name = rec.get("shareholder_name")
        key = _shareholder_name_key(name)
        if not key:
            anon.append(rec)
            continue
        if key in ordered:
            prev = ordered[key]
            updated = dict(prev)
            for k in FIELD_KEYS:
                v = clean_optional_field(rec.get(k))
                if v:
                    updated[k] = v
            ordered[key] = updated
        else:
            ordered[key] = {k: clean_optional_field(rec.get(k)) for k in FIELD_KEYS}
    return list(ordered.values()) + anon


def records_to_combined_field_dict(
    records: List[Dict[str, Optional[str]]],
) -> Dict[str, Optional[str]]:
    """多筆股東記錄合併為單一 dict（以 ； 分隔，供舊流程相容）。"""
    if not records:
        return {k: None for k in FIELD_KEYS}

    def _join(key: str) -> Optional[str]:
        parts = [clean_optional_field(r.get(key)) for r in records]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        if not any(parts):
            return None
        # 多名股東時保留空位，避免再拆分時婚姻/簽名與姓名錯位
        return "\x1e".join(p or "" for p in parts)

    return {
        "shareholder_name": _join("shareholder_name"),
        "marital_status_or_spouse": _join("marital_status_or_spouse"),
        "signature_type": _join("signature_type"),
        "spouse_name": _join("spouse_name"),
    }


def dict_to_shareholder_records(info: Dict[str, Optional[str]]) -> List[Dict[str, Optional[str]]]:
    """將單一 dict（可能含 ； 分隔）轉為多筆記錄（按索引對齊，不丟失婚姻/簽名）。"""
    names = split_multi_field_values(clean_optional_field(info.get("shareholder_name")) or "")
    maritals = split_multi_field_values(
        clean_optional_field(info.get("marital_status_or_spouse")) or ""
    )
    sigs = split_multi_field_values(clean_optional_field(info.get("signature_type")) or "")
    spouses = split_multi_field_values(clean_optional_field(info.get("spouse_name")) or "")
    row_count = len(names) if names else max(len(maritals), len(sigs), 0)
    if row_count == 0:
        return []
    rows: List[Dict[str, Optional[str]]] = []
    for i in range(row_count):
        m_val = clean_optional_field(maritals[i] if i < len(maritals) else None)
        s_val = clean_optional_field(spouses[i] if i < len(spouses) else None)
        if not s_val and len(spouses) == 1:
            s_val = clean_optional_field(spouses[0])
        rows.append(
            {
                "shareholder_name": clean_optional_field(names[i] if i < len(names) else None),
                "marital_status_or_spouse": m_val,
                "signature_type": clean_optional_field(sigs[i] if i < len(sigs) else None),
                "spouse_name": s_val if is_married_marital_status(m_val) else None,
            }
        )
    return rows


def _llm_item_to_record(item: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """單一股東 LLM JSON 物件 → 標準三欄（支援中英欄位名）。"""
    return {
        "shareholder_name": _to_opt_str(
            item.get("shareholder_name")
            or item.get("shareholder")
            or item.get("股東")
            or item.get("股東名字")
            or item.get("name")
        ),
        "marital_status_or_spouse": normalize_verbatim_marital(
            item.get("marital_status_or_spouse")
            or item.get("marital_status")
            or item.get("婚姻狀況")
            or item.get("配偶狀況")
            or item.get("estado_civil")
            or item.get("Estado civil")
        ),
        "signature_type": normalize_verbatim_signature(
            item.get("signature_type")
            or item.get("signature_method")
            or item.get("signing_method")
            or item.get("簽名方式")
            or item.get("forma_de_obrigar")
            or item.get("Forma de obrigar")
        ),
        "spouse_name": normalize_verbatim_spouse(
            item.get("spouse_name")
            or item.get("spouse")
            or item.get("配偶名字")
            or item.get("配偶姓名")
            or item.get("配偶")
            or item.get("cônjuge")
            or item.get("conjuge")
        ),
    }


def records_from_document_llm_data(data: Dict[str, Any]) -> List[Dict[str, Optional[str]]]:
    """整份文件 LLM 回覆：shareholders + 根層 signature_type（全檔共用）。"""
    doc_sig = salvage_signature_text(
        data.get("signature_type") or data.get("簽名方式")
    )
    records = parse_shareholder_records_from_llm_data(data)
    if not doc_sig:
        return records
    return [
        {
            **_normalize_record(r),
            "signature_type": doc_sig,
        }
        for r in records
    ]


def parse_shareholder_records_from_llm_data(
    data: Dict[str, Any],
) -> List[Dict[str, Optional[str]]]:
    """
    由 LLM JSON 產生股東記錄列表；保留 shareholders 陣列順序與空欄，
    避免 normalize 合併時丟失索引導致婚姻/簽名錯位。
    """
    if isinstance(data, list):
        data = {"shareholders": data}
    shareholders = data.get("shareholders")
    if isinstance(shareholders, list) and shareholders:
        records: List[Dict[str, Optional[str]]] = []
        for item in shareholders:
            if not isinstance(item, dict):
                continue
            rec = _normalize_record(_llm_item_to_record(item))
            if any(rec.get(k) for k in FIELD_KEYS):
                records.append(rec)
        if records:
            return records

    flat = normalize_parsed_output(data)
    if _fields_found(flat):
        return [_normalize_record(r) for r in dict_to_shareholder_records(flat)]
    return []


def align_page_level_fields(
    records: List[Dict[str, Optional[str]]],
    page_text: str,
) -> List[Dict[str, Optional[str]]]:
    """用整頁的婚姻狀況/簽名方式列表，補齊各股東記錄中缺漏的欄位（按順序對齊）。"""
    if not records or not page_text.strip():
        return records

    page_maritals = split_multi_field_values(extract_marital_status_macau_br(page_text))
    page_sigs = split_multi_field_values(extract_signature_type_macau_br(page_text))
    page_spouses = split_multi_field_values(extract_spouse_name_macau_br(page_text))
    n = len(records)
    aligned: List[Dict[str, Optional[str]]] = []

    for i, rec in enumerate(records):
        row = _normalize_record(rec)
        if not row.get("marital_status_or_spouse") and i < len(page_maritals):
            row["marital_status_or_spouse"] = page_maritals[i]
        if not row.get("spouse_name") and i < len(page_spouses):
            row["spouse_name"] = page_spouses[i]
        elif not row.get("spouse_name") and len(page_spouses) == 1:
            row["spouse_name"] = page_spouses[0]
        if not row.get("signature_type") and page_sigs:
            if len(page_sigs) == n and i < len(page_sigs):
                row["signature_type"] = page_sigs[i]
            elif len(page_sigs) == 1:
                row["signature_type"] = page_sigs[0]
        aligned.append(_normalize_record(row))
    return aligned


def records_need_field_enrich(records: List[Dict[str, Optional[str]]]) -> bool:
    """有股東姓名且仍缺婚姻或簽名時提示補強。"""
    if not records:
        return False
    has_name = any(clean_optional_field(r.get("shareholder_name")) for r in records)
    if not has_name:
        return False
    for rec in records:
        if not clean_optional_field(rec.get("marital_status_or_spouse")):
            return True
        if not clean_optional_field(rec.get("signature_type")):
            return True
    return False


def _page_has_shareholder_entries(records: List[Dict[str, Optional[str]]]) -> bool:
    return any(clean_optional_field(r.get("shareholder_name")) for r in records)


def _normalize_record(rec: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    row = {k: clean_optional_field(rec.get(k)) for k in FIELD_KEYS}
    row = fix_record_marital_signature_fields(row)
    return apply_spouse_name_rules(row)


def _page_shareholder_count(records: List[Dict[str, Optional[str]]]) -> int:
    return sum(1 for r in records if clean_optional_field(r.get("shareholder_name")))


def index_last_shareholder_page(
    page_records: List[List[Dict[str, Optional[str]]]],
    page_texts: Optional[List[str]] = None,
) -> int:
    """最後一個含股東姓名的頁索引（0-based），無則 -1。"""
    for i in range(len(page_records) - 1, -1, -1):
        if _page_has_shareholder_entries(page_records[i]):
            return i
    if page_texts:
        for i in range(len(page_records) - 1, -1, -1):
            if i < len(page_texts) and page_text_has_shareholder_section(page_texts[i]):
                return i
    return -1


def index_shareholder_list_page(
    page_records: List[List[Dict[str, Optional[str]]]],
    page_texts: Optional[List[str]] = None,
) -> int:
    """
    選擇「股東及股」正式清單頁：最後一個在該區段內有 ≥2 名「1) 股東 Sócio」的頁。
    避免誤用轉股/修改章程頁裡零散出現的股東姓名。
    """
    list_idx = -1
    best_n = 0
    if page_texts:
        for i, page_text in enumerate(page_texts):
            section = extract_socio_quota_section_text(page_text)
            n = count_numbered_shareholders(section)
            if n >= 2 and n >= best_n:
                best_n = n
                list_idx = i
    if list_idx >= 0:
        return list_idx
    for i in range(len(page_records)):
        if _page_shareholder_count(page_records[i]) >= 2:
            list_idx = i
    if list_idx >= 0:
        return list_idx
    return index_last_shareholder_page(page_records, page_texts)


def merge_shareholder_records_across_pages(
    page_records: List[List[Dict[str, Optional[str]]]],
    page_texts: Optional[List[str]] = None,
    page_number_offset: int = 0,
) -> tuple[List[Dict[str, Optional[str]]], Optional[int]]:
    """
    多頁皆有股東時只採用**股東清單頁**（見 index_shareholder_list_page）。
    若第 2 頁 6 人、第 5 頁 3 人 → 第 5 頁為最後一個 ≥2 人的清單頁，採 3 人。
    """
    if not page_records:
        return [], None

    list_idx = index_shareholder_list_page(page_records, page_texts)
    if list_idx < 0:
        return [], None

    result = [_normalize_record(r) for r in page_records[list_idx]]
    if page_texts and list_idx < len(page_texts):
        result = align_page_level_fields(result, page_texts[list_idx])
    chosen_page = page_number_offset + list_idx + 1
    return result, chosen_page


def parse_macau_br_fields_from_page_text(text: str) -> Dict[str, Optional[str]]:
    """從單頁 OCR 文本萃取三欄（規則/啟發式）。"""
    records = extract_shareholder_records_macau_br(text)
    if records:
        return records_to_combined_field_dict(records)
    info: Dict[str, Optional[str]] = {k: None for k in FIELD_KEYS}
    info = _merge_extracted(info, parse_info_with_heuristics(text))
    info = _merge_extracted(info, parse_info_with_regex(text))
    return info


def parse_macau_br_records_from_page_text(text: str) -> List[Dict[str, Optional[str]]]:
    """單頁股東記錄列表。"""
    records = extract_shareholder_records_macau_br(text)
    if records:
        return records
    info = parse_macau_br_fields_from_page_text(text)
    return dict_to_shareholder_records(info) if _fields_found(info) else []


def _fields_found(info: Dict[str, Optional[str]]) -> bool:
    return any(info.get(k) for k in ("shareholder_name", "marital_status_or_spouse", "signature_type"))


def diagnose_ocr_for_target_fields(text: str, max_pages: Optional[int]) -> str:
    """若 OCR 文本缺少關鍵字，提示可能原因。"""
    hints: List[str] = []
    lower = text.lower()
    if not re.search(r"股東|shareholder|s[oó]cio|socio", text, re.IGNORECASE):
        hints.append("OCR 文本未見「股東」相關字樣，資料可能在後面頁面（請加大 --max_pages 或掃描全部頁）")
    if not re.search(r"配偶|婚姻|marital|c[oô]njuge|estado\s*civil", text, re.IGNORECASE):
        hints.append("未見配偶/婚姻相關字樣")
    if not re.search(r"簽名方式|Forma\s+de\s+obrigar|簽名|簽署|assinatura", text, re.IGNORECASE):
        hints.append("未見「簽名方式 / Forma de obrigar」相關字樣")
    if max_pages:
        hints.append(f"本次僅 OCR 前 {max_pages} 頁")
    if len(text) < 500:
        hints.append("OCR 文本過短，可能 DPI 過低或掃描品質差，建議提高 --dpi 至 200")
    return "；".join(hints) if hints else ""


def _clean_shareholder_name(raw: str) -> Optional[str]:
    """清理股東姓名：保留「中文 + 外文」格式，去掉後續欄位雜訊。"""
    val = re.sub(r"\s+", " ", raw.strip())
    val = re.split(
        r"\s+(?:性別|Sexo|Sexg|Estado\s+civil|婚姻|配偶|C[oô]njuge|簽名|Quota|出資|"
        r"Administrac|管理|Socio|股東|S[oó]cio|Facto|編號)\b",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not val or len(val) < 3:
        return None
    if "有限公司" in val or "公司名義" in val:
        return None
    if re.match(r"^[\d\s\W]+$", val):
        return None
    return val


def _append_unique_ordered(values: List[str], seen: set[str], item: str) -> None:
    key = re.sub(r"\s+", " ", item.strip().lower())
    if key in seen:
        return
    seen.add(key)
    values.append(item.strip())


def _collect_all_matches(
    text: str,
    patterns: List[str],
    cleaner: Callable[[str], Optional[str]],
    line_predicate: Optional[Callable[[str], bool]] = None,
    line_split: bool = False,
) -> List[str]:
    """依出現順序收集所有匹配值（去重，保留先後順序）。"""
    found: List[str] = []
    seen: set[str] = set()
    for p in patterns:
        for m in re.finditer(p, text, flags=re.IGNORECASE):
            val = cleaner(m.group(1))
            if val:
                _append_unique_ordered(found, seen, val)
    if line_predicate and line_split:
        for line in text.splitlines():
            if not line_predicate(line):
                continue
            if not re.search(r"[:：]", line):
                continue
            parts = re.split(r"[:：]", line, maxsplit=1)
            if len(parts) == 2:
                val = cleaner(parts[1])
                if val:
                    _append_unique_ordered(found, seen, val)
    return found


def extract_shareholder_names_macau_br(text: str) -> Optional[str]:
    """
    澳門商業登記：擷取本頁/本文所有股東姓名（1) 股東 Sócio：…），以 ； 連接供後續拆行。
    """
    names = _collect_all_matches(
        text,
        [
            r"(?:\d+\)\s*)?股東\s*S[oó]c[ií]?[oa]?\s*[:：]\s*([^\n\r]+)",
            r"(?:\d+\)\s*)?股東\s*[:：]\s*([^\n\r]+)",
        ],
        _clean_shareholder_name,
        line_predicate=lambda ln: bool(
            re.search(r"股東", ln, re.I)
            and re.search(r"S[oó]c[ií]?[oa]?|Sócio", ln, re.I)
        ),
        line_split=True,
    )
    return "；".join(names) if names else None


def _clean_marital_status(raw: str) -> Optional[str]:
    """清理婚姻狀況：保留「中文 + 外文」如 已婚 casado、離婚 divorciada。"""
    val = strip_field_label_prefix(raw.strip(), "marital")
    val = re.sub(r"\s+", " ", val)
    val = re.sub(r"^(?:男|女)\s*[MFmf]\s+", "", val)
    val = re.sub(
        r"^(?:性別\s*Sexo\s*[:：]\s*)?(?:男|女)\s*[MFmf]\s*",
        "",
        val,
        flags=re.IGNORECASE,
    )
    val = strip_field_label_prefix(val, "marital")
    val = re.split(
        r"\s+(?:配偶\s*C[oô]njuge|配偶\s*[:：]|C[oô]njuge\s*[:：]|"
        r"財產|Regime\s+de\s+bens|"
        r"\d+\)\s*股東|股東\s*S[oó]cio|簽名|Quota|Domicil|住所|Administrac)\b",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not val or len(val) < 2:
        return None
    return val


def extract_marital_status_macau_br(text: str) -> Optional[str]:
    """澳門商業登記：本頁所有婚姻狀況，以 ； 連接。"""
    statuses = _collect_all_matches(
        text,
        [
            r"婚姻狀況\s*Estado\s*civil\s*[:：]\s*([^\n\r]+)",
            r"婚姻狀況\s*[:：]\s*([^\n\r]+)",
            r"Estado\s*civil\s*[:：]\s*([^\n\r]+)",
        ],
        _clean_marital_status,
        line_predicate=lambda ln: bool(re.search(r"婚姻狀況|Estado\s*civil", ln, re.I)),
        line_split=True,
    )
    return "；".join(statuses) if statuses else None


def is_married_marital_status(marital: Optional[str]) -> bool:
    """婚姻狀況是否為已婚（才填配偶姓名）。"""
    if not marital:
        return False
    t = marital.strip()
    if re.search(r"未婚|單身|離婚|鰥|寡", t) and not re.search(r"已婚", t):
        return False
    if re.search(r"已婚|再婚", t):
        return True
    if re.search(r"\bcasad[oa]\b", t, re.IGNORECASE):
        return True
    return False


def _clean_spouse_name(raw: str) -> Optional[str]:
    """清理配偶姓名：中文 + 可選外文名。"""
    val = (raw or "").strip()
    val = re.sub(r"\s+", " ", val)
    val = re.sub(
        r"^(?:配偶\s*)?C[oô]njug\w*\s*[:：]\s*",
        "",
        val,
        flags=re.IGNORECASE,
    ).strip()
    val = re.split(
        r"\s+(?:財產制度|Regime\s+de\s+bens|住所|Domicil|股額|Quota|"
        r"\d+\)\s*股東|股東\s*S[oó]cio|簽名|性別|Sexo|婚姻狀況|Estado\s+civil)\b",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    val = val.rstrip("，,;；.")
    if len(val) < 2:
        return None
    if re.match(r"^[\d\s\W]+$", val):
        return None
    return val


def extract_spouse_name_macau_br(text: str) -> Optional[str]:
    """澳門商業登記：本頁「配偶 Cônjuge：」後姓名，多位以 ； 連接。"""
    spouses = _collect_all_matches(
        text,
        [
            r"配偶\s*C[oô]njug\w*\s*[:：]\s*([^\n\r]+)",
            r"配偶\s*[:：]\s*([^\n\r]+)",
            r"(?:已婚|casad[oa])[^,\n]{0,60}?配偶\s*c[oô]njug\w*\s+([^,，\n]+)",
        ],
        _clean_spouse_name,
        line_predicate=lambda ln: bool(re.search(r"配偶|C[oô]njug", ln, re.I)),
        line_split=True,
    )
    return "；".join(spouses) if spouses else None


def normalize_verbatim_spouse(value: Any) -> Optional[str]:
    text = clean_optional_field(value)
    if not text:
        return None
    cleaned = _clean_spouse_name(text)
    return cleaned if cleaned else clean_optional_field(text)


def apply_spouse_name_rules(row: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    """僅在已婚且有明示配偶姓名時保留 spouse_name。"""
    marital = clean_optional_field(row.get("marital_status_or_spouse"))
    spouse = normalize_verbatim_spouse(row.get("spouse_name"))
    if not is_married_marital_status(marital):
        row["spouse_name"] = None
    else:
        row["spouse_name"] = spouse
    return row


def extract_signature_type_macau_br(text: str) -> Optional[str]:
    """澳門商業登記：本頁所有簽名方式說明，以 ； 連接。"""
    sigs = _collect_all_matches(
        text,
        [
            r"簽名方式\s*(?:Forma\s+de\s+obrigar)?\s*[:：]\s*([^\n\r]+)",
            r"Forma\s+de\s+obrigar\s*[:：]\s*([^\n\r]+)",
            r"簽名方式\s*[:：]\s*([^\n\r]+)",
        ],
        _clean_signature_value,
        line_predicate=lambda ln: bool(re.search(r"簽名方式|Forma\s+de\s+obrigar", ln, re.I)),
        line_split=True,
    )
    return "；".join(sigs) if sigs else None


def _clean_signature_value(raw: str) -> Optional[str]:
    """清理簽名方式欄位，去掉誤抓的登記編號等。"""
    val = raw.strip()
    val = re.sub(r"\s+", " ", val)
    # 去掉常見誤抓尾綴（登記編號、下一欄標題）
    val = re.split(
        r"\s+(?:Estado\s+civil|股東|Socio|編號|N[°º]|登記|Ap\.|facto)\b",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if len(val) < 4:
        return None
    if re.match(r"^[\d\s\W]+$", val):
        return None
    return val


def parse_info_with_heuristics(text: str) -> Dict[str, Optional[str]]:
    """
    針對商業登記/申報表等混合格式（中葡英）的啟發式萃取。
    """
    extracted: Dict[str, Optional[str]] = {
        "shareholder_name": None,
        "marital_status_or_spouse": None,
        "signature_type": None,
    }

    extracted["marital_status_or_spouse"] = extract_marital_status_macau_br(text)
    extracted["signature_type"] = extract_signature_type_macau_br(text)
    extracted["shareholder_name"] = extract_shareholder_names_macau_br(text)

    return extracted


def parse_info_with_regex(text: str) -> Dict[str, Optional[str]]:
    """
    方案 A：Regex 萃取（適合表單格式固定時）。
    可依你的實際文件格式再微調 pattern。
    """
    patterns = {
        "shareholder_name": [
            r"(?:\d+\)\s*)?股東\s*S[oó]c[ií]?[oa]?\s*[:：]\s*([^\n\r]+)",
        ],
        "marital_status_or_spouse": [
            r"婚姻狀況\s*Estado\s*civil\s*[:：]\s*([^\n\r]+)",
            r"Estado\s*civil\s*[:：]\s*([^\n\r]+)",
        ],
        "signature_type": [
            r"簽名方式\s*(?:Forma\s+de\s+obrigar)?\s*[:：]\s*([^\n\r]+)",
            r"Forma\s+de\s+obrigar\s*[:：]\s*([^\n\r]+)",
        ],
    }

    extracted: Dict[str, Optional[str]] = {
        "shareholder_name": extract_shareholder_names_macau_br(text),
        "marital_status_or_spouse": extract_marital_status_macau_br(text),
        "signature_type": extract_signature_type_macau_br(text),
    }

    for key, p_list in patterns.items():
        if extracted.get(key):
            continue
        last_val: Optional[str] = None
        for p in p_list:
            for m in re.finditer(p, text, flags=re.IGNORECASE):
                if key == "signature_type":
                    v = _clean_signature_value(m.group(1))
                elif key == "shareholder_name":
                    v = _clean_shareholder_name(m.group(1))
                elif key == "marital_status_or_spouse":
                    v = _clean_marital_status(m.group(1))
                else:
                    v = m.group(1).strip() or None
                if v:
                    last_val = v
        if last_val:
            extracted[key] = last_val

    return extracted


def normalize_llm_base_url(base_url: Optional[str]) -> Optional[str]:
    """統一為 OpenAI 相容的 /v1 根路徑（可傳 http://host:8000 或 .../v1）。"""
    if not base_url:
        return None
    u = base_url.strip().rstrip("/")
    if not u.endswith("/v1"):
        u = f"{u}/v1"
    return u


def build_openai_client(
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    timeout: Optional[float] = None,
):
    """建立 OpenAI 客戶端；支援官方 API 或內網 OpenAI 相容服務（如 vLLM）。"""
    from openai import OpenAI

    api_key = llm_api_key or os.getenv("OPENAI_API_KEY") or "local"
    base_url = normalize_llm_base_url(llm_base_url or os.getenv("OPENAI_BASE_URL"))
    kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    if timeout is not None and timeout > 0:
        kwargs["timeout"] = timeout
    return OpenAI(**kwargs)


def list_server_model_ids(
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> List[str]:
    """列出伺服器 /v1/models 的模型 ID。"""
    client = build_openai_client(llm_base_url=llm_base_url, llm_api_key=llm_api_key)
    resp = client.models.list()
    return [m.id for m in resp.data]


def is_likely_vision_model(model_id: str) -> bool:
    u = model_id.upper()
    return any(k in u for k in ("VL", "VISION", "LLAVA", "BAKLLAVA", "MOONDREAM", "PIXTRAL"))


_LLM_MODEL_RESOLVE_CACHE: Dict[str, str] = {}


def resolve_llm_model(
    model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    prefer_vision: bool = False,
) -> str:
    """
    解析實際模型 ID（模糊比對）。
    prefer_vision=True 時，若指定模型不在清單中，嘗試選第一個名稱含 VL 的模型。
    """
    cache_key = f"{normalize_llm_base_url(llm_base_url) or ''}|{model}|{prefer_vision}"
    if cache_key in _LLM_MODEL_RESOLVE_CACHE:
        return _LLM_MODEL_RESOLVE_CACHE[cache_key]

    try:
        ids = list_server_model_ids(llm_base_url, llm_api_key)
    except Exception as e:
        logging.warning("無法列出伺服器模型，將直接使用: %s (%s)", model, e)
        _LLM_MODEL_RESOLVE_CACHE[cache_key] = model
        return model

    resolved = model
    if model in ids:
        resolved = model
    else:
        needle = model.lower().replace(".gguf", "")
        for mid in ids:
            if needle in mid.lower() or mid.lower() in needle:
                logging.info("模型名稱對應: %s -> %s", model, mid)
                resolved = mid
                break
        else:
            if prefer_vision:
                vision_ids = [mid for mid in ids if is_likely_vision_model(mid)]
                if len(vision_ids) == 1:
                    logging.info("自動選用視覺模型: %s", vision_ids[0])
                    resolved = vision_ids[0]
                elif vision_ids:
                    logging.warning("找到多個視覺模型: %s", ", ".join(vision_ids))

    _LLM_MODEL_RESOLVE_CACHE[cache_key] = resolved
    return resolved


DOCUMENT_FULLTEXT_EXTRACT_PROMPT = """
你是澳門商業登記（Registo Comercial）書面報告分析專家。以下為**整份**掃描文件轉錄文字（可能含多頁）。

請完成：

1) **股東清單**（shareholders）
   - 優先找「股東及股 Sócio(s) e quota(s)」區段內、以 **1) 2) …** 編號列出的股東（設立或章程修改中的正式清單）。
   - 若全文有多段「股東及股」，採用**最後一段**編號清單（通常反映最新股東結構）。
   - **不要**把「股之轉讓」「權利主體」「義務主體」等登錄段落裡單獨出現的股東當成清單成員（除非全文沒有 1) 2) 編號清單）。
   - shareholder_name：「股東 Sócio：」後姓名，格式「中文名 + 空格 + 外文名」。

2) **配偶狀況**（marital_status_or_spouse，每位各一項）
   - 在該股東**同一區塊／附近**找「婚姻狀況 Estado civil：」後文字，原樣抄寫（例：已婚 casado、離婚 divorciada、未婚 solteiro, maior）。
   - 不要與其他股東共用同一婚姻狀況（除非文件中確實相同且各自區塊都有寫）。

3) **配偶名字**（spouse_name，僅已婚時）
   - 僅當該股東婚姻為已婚（含 casado/casada）時，在**同一區塊**找「配偶 Cônjuge：」後姓名（中文+空格+外文）。
   - 未婚、離婚、或文件中無配偶欄位 → null；不要猜測。

4) **簽名方式**（signature_type，整份文件通常**只有一種**）
   - 在全文找「簽名方式 Forma de obrigar：」後**整句中文**（例：壹名行政管理機關成員以公司名義作出）。
   - 只輸出一個 signature_type；填在 JSON 根層，並可複製到每位股東（相同文字）。

只輸出一個 JSON：
{{"shareholders": [
  {{"shareholder_name": "吳志偉 NG CHI WAI", "marital_status_or_spouse": "已婚 casado", "spouse_name": "袁曉貞 UN HIO CHENG"}},
  {{"shareholder_name": "譚雪英 TAM SUT IENG", "marital_status_or_spouse": "離婚 divorciada", "spouse_name": null}}
], "signature_type": "壹名行政管理機關成員以公司名義作出"}}
找不到的欄位填 null。不要輸出 JSON 以外文字。
"""

VISION_TRANSCRIBE_PAGE_PROMPT = """
你是專業 OCR。請將此澳門商業登記掃描頁的**所有可見文字**逐字轉錄輸出。

要求：
- 保留中文、葡文、數字、標點與換行
- 保留標籤原文，例如：股東 Sócio：、婚姻狀況 Estado civil：、簽名方式 Forma de obrigar：
- 保留編號 1) 2) 3) 等
- 不要摘要、不要解釋、不要 JSON、不要翻譯

只輸出轉錄文字。
"""

_MARITAL_PT_RE = re.compile(
    r"\b(solteiro|solteira|casado|casada|divorciad[oa]|vi[uú]vo|vi[uú]va|separad[oa])\b",
    re.IGNORECASE,
)
_MARITAL_CN_RE = re.compile(r"(已婚|未婚|單身|離婚|鰥|寡|再婚)")
_ADULT_PT_RE = re.compile(r"\b(maior|menor)\b", re.IGNORECASE)
_SIGNATURE_CN_MARKERS = (
    "以公司名義",
    "公司名義",
    "行政管理",
    "簽署",
    "作出",
    "股東會",
    "機關成員",
    "成員以",
    "名義簽",
    "名義作出",
    "名義管理",
)


def is_marital_portuguese_fragment(text: Optional[str]) -> bool:
    """簽名欄誤填葡文婚姻狀態（如 solteiro, maior）。"""
    if not text:
        return False
    t = text.strip()
    if any(k in t for k in _SIGNATURE_CN_MARKERS):
        return False
    if _MARITAL_PT_RE.search(t):
        return True
    if _ADULT_PT_RE.search(t) and not re.search(r"[\u4e00-\u9fff]{4,}", t):
        return True
    return False


def is_marital_chinese_fragment(text: Optional[str]) -> bool:
    if not text:
        return False
    return bool(_MARITAL_CN_RE.search(text)) or "成年" in text or "未成年" in text


def combine_marital_cn_pt(
    chinese_part: Optional[str], portuguese_part: Optional[str]
) -> Optional[str]:
    """合併「未婚，成年」+「solteiro, maior」→「未婚 solteiro, maior」。"""
    cn = re.sub(r"\s+", " ", (chinese_part or "").strip())
    pt = re.sub(r"\s+", " ", (portuguese_part or "").strip())
    cn = re.sub(r"[，,]\s*(成年|未成年)\s*$", "", cn).strip()
    if not cn and not pt:
        return None
    if cn and _MARITAL_PT_RE.search(cn) and not pt:
        return clean_optional_field(cn)
    if cn and pt:
        if _MARITAL_PT_RE.search(cn):
            return clean_optional_field(cn)
        return clean_optional_field(f"{cn} {pt}")
    return clean_optional_field(cn or pt)


def fix_record_marital_signature_fields(
    row: Dict[str, Optional[str]],
) -> Dict[str, Optional[str]]:
    """修正婚姻狀況與簽名方式欄位對調、或中英文拆成兩欄的問題。"""
    m = clean_optional_field(row.get("marital_status_or_spouse")) or ""
    s = clean_optional_field(row.get("signature_type")) or ""

    if s and is_marital_portuguese_fragment(s) and not is_plausible_signature(s):
        row["marital_status_or_spouse"] = combine_marital_cn_pt(m, s)
        row["signature_type"] = None
        return row

    if m and is_plausible_signature(m) and not is_marital_chinese_fragment(m):
        if not s or not is_plausible_signature(s):
            row["signature_type"] = m
            row["marital_status_or_spouse"] = None
        return row

    if m and is_marital_chinese_fragment(m):
        row["marital_status_or_spouse"] = combine_marital_cn_pt(m, None)

    if s and not is_plausible_signature(s):
        row["signature_type"] = None

    return row


def strip_field_label_prefix(value: str, field_kind: str) -> str:
    """若 LLM 連標籤一起抄，去掉標籤只留冒號後內容。"""
    val = re.sub(r"\s+", " ", (value or "").strip())
    if not val:
        return val
    patterns: List[str] = []
    if field_kind == "marital":
        patterns = [
            r"^婚姻狀況\s*Estado\s*civil\s*[:：]\s*",
            r"^Estado\s*civil\s*[:：]\s*",
            r"^婚姻狀況\s*[:：]\s*",
        ]
    elif field_kind == "signature":
        patterns = [
            r"^簽名方式\s*Forma\s+de\s+obrigar\s*[:：]\s*",
            r"^Forma\s+de\s+obrigar\s*[:：]\s*",
            r"^簽名方式\s*[:：]\s*",
        ]
    for pat in patterns:
        val = re.sub(pat, "", val, flags=re.IGNORECASE).strip()
    return val


def normalize_verbatim_marital(value: Any) -> Optional[str]:
    text = clean_optional_field(value)
    if not text:
        return None
    if is_plausible_signature(text) and not is_marital_chinese_fragment(text):
        return None
    text = strip_field_label_prefix(text, "marital")
    cleaned = _clean_marital_status(text)
    text = cleaned if cleaned else text
    if is_marital_portuguese_fragment(text) and not is_marital_chinese_fragment(text):
        return clean_optional_field(text)
    return clean_optional_field(text)


def normalize_verbatim_signature(value: Any) -> Optional[str]:
    return salvage_signature_text(value)


def is_plausible_signature(text: Optional[str]) -> bool:
    """簽名方式應為完整中文句（澳門商登 Forma de obrigar），不是葡文婚姻用語。"""
    if not text or len(text) < 6:
        return False
    if is_marital_portuguese_fragment(text):
        return False
    if any(k in text for k in _SIGNATURE_CN_MARKERS):
        return True
    if re.search(r"[\u4e00-\u9fff]{4,}", text) and any(
        k in text for k in ("公司", "簽", "名義", "管理", "成員", "行政", "機關", "股東")
    ):
        return True
    if text.startswith("壹") and re.search(r"[\u4e00-\u9fff]{3,}", text):
        return True
    return False


def salvage_signature_text(value: Any) -> Optional[str]:
    """盡量保留簽名方式中文句（略放寬驗證）。"""
    text = clean_optional_field(value)
    if not text:
        return None
    if is_marital_portuguese_fragment(text):
        return None
    text = strip_field_label_prefix(text, "signature")
    text = re.sub(r"\s+", " ", text).strip()
    if is_plausible_signature(text):
        return text
    if len(text) >= 6 and re.search(r"[\u4e00-\u9fff]{3,}", text):
        if any(k in text for k in ("管理", "行政", "公司", "名義", "成員", "機關")):
            return text
    return None


def image_to_jpeg_data_url(image: Image.Image, max_width: int = 1400, quality: int = 82) -> str:
    """將 PIL 圖轉為 JPEG data URL，縮小以加快上傳與推論。"""
    img = preprocess_image_for_ocr(image, max_width=max_width) if max_width > 0 else image
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def get_document_images(
    file_path: Path,
    poppler_path: Optional[str] = None,
    dpi: int = 200,
    max_pages: Optional[int] = None,
    pdf_threads: int = 2,
    show_progress: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    pdf_backend: str = "auto",
    page_start: int = 1,
) -> List[Image.Image]:
    """PDF/圖片 → PIL 圖片列表（不跑 OCR）。"""
    ext = file_path.suffix.lower()
    if ext in SUPPORTED_PDF_EXTS:
        images = convert_pdf_to_images(
            file_path,
            poppler_path=poppler_path,
            dpi=dpi,
            max_pages=max_pages,
            pdf_threads=pdf_threads,
            show_progress=show_progress,
            progress_callback=progress_callback,
            pdf_backend=pdf_backend,
        )
    elif ext in SUPPORTED_IMAGE_EXTS:
        images = [Image.open(file_path)]
    else:
        raise ValueError(f"不支援的檔案格式: {file_path.suffix}")

    if page_start > 1:
        images = images[page_start - 1 :]
    return images


def _vision_not_supported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "mmproj" in msg or "image input is not supported" in msg or "multimodal" in msg


def test_llm_vision(
    llm_model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> bool:
    """測試內網 LLM 是否支援圖片輸入（需 llama.cpp 載入 vision + mmproj）。"""
    tiny = Image.new("RGB", (32, 32), color=(240, 240, 240))
    try:
        parse_info_with_llm_vision(
            [tiny],
            model=llm_model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            max_width=32,
        )
        return True
    except Exception as e:
        if _vision_not_supported_error(e):
            logging.error(
                "此模型不支援讀圖：%s\n"
                "請在 llama.cpp 伺服器載入「視覺模型 + mmproj」，或改用 --parse_mode hybrid + --use_ocr_cache。",
                e,
            )
        else:
            logging.error("視覺 LLM 測試失敗: %s", e)
        return False


def _run_with_wait_heartbeat(
    fn: Callable[[], str],
    *,
    show_progress: bool,
    label: str,
    interval_sec: float = 30.0,
) -> str:
    """長時間 LLM 請求期間定期提示仍在等待（避免誤以為程式卡住）。"""
    if not show_progress:
        return fn()

    done = threading.Event()
    start = time.perf_counter()

    def _heartbeat() -> None:
        while not done.wait(interval_sec):
            elapsed = int(time.perf_counter() - start)
            tqdm.write(f"  … {label}（已等待 {elapsed} 秒，伺服器處理中）…")

    thread = threading.Thread(target=_heartbeat, daemon=True)
    thread.start()
    try:
        return fn()
    finally:
        done.set()
        thread.join(timeout=1.0)


def _clean_vision_transcription(raw: str) -> str:
    """去掉模型可能加的 markdown 外殼。"""
    text = raw.strip()
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _vision_llm_chat_image(
    client: Any,
    model: str,
    image: Image.Image,
    prompt: str,
    page_label: str,
    max_width: int,
    jpeg_quality: int,
    max_tokens: int,
    show_progress: bool = False,
) -> str:
    """單頁視覺 LLM 請求；回傳模型原始文字。"""
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": prompt.strip()},
        {"type": "text", "text": page_label},
        {
            "type": "image_url",
            "image_url": {
                "url": image_to_jpeg_data_url(image, max_width=max_width, quality=jpeg_quality)
            },
        },
    ]

    def _call() -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    return _run_with_wait_heartbeat(
        _call, show_progress=show_progress, label=page_label.strip("（）")
    )


def _vision_llm_transcribe_page(
    client: Any,
    model: str,
    image: Image.Image,
    page_label: str,
    max_width: int,
    jpeg_quality: int,
    max_tokens: int,
    show_progress: bool = False,
) -> str:
    """視覺 LLM 整頁轉錄（逐頁，準確率較佳）。"""
    raw = _vision_llm_chat_image(
        client,
        model,
        image,
        VISION_TRANSCRIBE_PAGE_PROMPT,
        page_label,
        max_width=max_width,
        jpeg_quality=jpeg_quality,
        max_tokens=max_tokens,
        show_progress=show_progress,
    )
    return _clean_vision_transcription(raw)


def records_from_transcribed_page_text(
    text: str,
    document_signature: Optional[str] = None,
) -> List[Dict[str, Optional[str]]]:
    """由轉錄文字萃取；優先「股東及股」區段內 1) 2) 編號清單。"""
    if not text.strip():
        return []

    section = extract_socio_quota_section_text(text)
    records = extract_shareholder_records_macau_br(section)
    if not records:
        records = extract_shareholder_records_macau_br(text)
    if not records:
        records = parse_macau_br_records_from_page_text(section) or parse_macau_br_records_from_page_text(
            text
        )
    if not records:
        return []

    records = align_page_level_fields(records, section)
    page_sig = (
        salvage_signature_text(extract_signature_type_macau_br(section))
        or salvage_signature_text(extract_signature_type_macau_br(text))
        or document_signature
    )

    finalized: List[Dict[str, Optional[str]]] = []
    for rec in records:
        row = fix_record_marital_signature_fields(_normalize_record(rec))
        if page_sig:
            row["signature_type"] = page_sig
        finalized.append(row)
    return finalized


def vision_transcribe_all_pages(
    images: List[Image.Image],
    model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    max_width: int = 2600,
    jpeg_quality: int = 92,
    page_number_offset: int = 0,
    vision_max_tokens: int = 8192,
    vision_parallel: int = 1,
    llm_timeout: float = 600.0,
    show_progress: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> tuple[List[str], str]:
    """視覺 LLM 逐頁轉錄，回傳 (各頁文字列表, 合併全文)。"""
    client = build_openai_client(
        llm_base_url=llm_base_url, llm_api_key=llm_api_key, timeout=llm_timeout
    )
    model = resolve_llm_model(
        model, llm_base_url=llm_base_url, llm_api_key=llm_api_key, prefer_vision=True
    )
    total_pages = len(images)
    parallel = max(1, vision_parallel)
    page_heartbeat = show_progress and parallel <= 1

    def _transcribe_one(page_idx: int, img: Image.Image) -> tuple[int, str]:
        pdf_page_no = page_number_offset + page_idx + 1
        text = _vision_llm_transcribe_page(
            client,
            model,
            img,
            f"（PDF 第 {pdf_page_no} 頁）",
            max_width=max_width,
            jpeg_quality=jpeg_quality,
            max_tokens=vision_max_tokens,
            show_progress=page_heartbeat,
        )
        return page_idx, text

    page_texts: List[str] = []

    if parallel <= 1:
        for page_idx, img in enumerate(images):
            pdf_page_no = page_number_offset + page_idx + 1
            if progress_callback:
                progress_callback("transcribe", page_idx + 1, total_pages)
            if show_progress:
                tqdm.write(f"  → 轉錄第 {pdf_page_no} 頁...")
            _, page_text = _transcribe_one(page_idx, img)
            page_texts.append(page_text)
    else:
        if show_progress:
            tqdm.write(f"  → 並行轉錄（同時最多 {parallel} 頁）...")
        page_texts = [""] * total_pages
        done_count = 0
        progress_lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = [
                executor.submit(_transcribe_one, page_idx, img)
                for page_idx, img in enumerate(images)
            ]
            for fut in as_completed(futures):
                page_idx, page_text = fut.result()
                page_texts[page_idx] = page_text
                with progress_lock:
                    done_count += 1
                    n_done = done_count
                if progress_callback:
                    progress_callback("transcribe", n_done, total_pages)
                if show_progress:
                    pdf_page_no = page_number_offset + page_idx + 1
                    tqdm.write(f"  ✓ 第 {pdf_page_no} 頁完成 ({n_done}/{total_pages})")

    full = "\n\n".join(
        f"--- PDF 第 {page_number_offset + i + 1} 頁 ---\n{t}"
        for i, t in enumerate(page_texts)
        if t.strip()
    )
    return page_texts, full


def llm_extract_shareholders_from_full_document(
    full_text: str,
    model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    max_input_chars: int = 120000,
) -> List[Dict[str, Optional[str]]]:
    """整份轉錄文字一次送 LLM，依股東區塊取婚姻狀況，簽名方式全檔一句。"""
    if not full_text.strip():
        return []

    body = full_text.strip()
    if len(body) > max_input_chars:
        body = body[:max_input_chars] + "\n\n[…後文已截斷…]"

    prompt = f"{DOCUMENT_FULLTEXT_EXTRACT_PROMPT.strip()}\n\n=== 整份文件轉錄 ===\n{body}"

    client = build_openai_client(llm_base_url=llm_base_url, llm_api_key=llm_api_key)
    model = resolve_llm_model(model, llm_base_url=llm_base_url, llm_api_key=llm_api_key)

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=4096,
    )
    raw = (resp.choices[0].message.content or "").strip()
    data = safe_json_load(raw)
    records = records_from_document_llm_data(data)
    return [_normalize_record(r) for r in records if any(r.get(k) for k in FIELD_KEYS)]


def parse_info_with_llm_vision_document(
    images: List[Image.Image],
    model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    max_width: int = 1400,
    jpeg_quality: int = 88,
    page_number_offset: int = 0,
    vision_max_tokens: int = 8192,
    vision_parallel: int = 1,
    llm_timeout: float = 600.0,
    show_progress: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> tuple[
    List[Dict[str, Optional[str]]],
    Optional[int],
    List[List[Dict[str, Optional[str]]]],
    str,
    str,
]:
    """
    整份文件：先視覺轉錄 → 合併全文 → 一次 LLM 找股東／附近婚姻／全檔簽名方式。
    """
    if not images:
        raise ValueError("沒有可送出的頁面圖片")

    hi_width = max_width
    hi_quality = min(95, jpeg_quality + 4)

    if show_progress:
        tqdm.write(f"  → 共 {len(images)} 頁，逐頁轉錄...")

    try:
        page_texts, full_transcription = vision_transcribe_all_pages(
            images,
            model=model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            max_width=hi_width,
            jpeg_quality=hi_quality,
            page_number_offset=page_number_offset,
            vision_max_tokens=vision_max_tokens,
            vision_parallel=vision_parallel,
            llm_timeout=llm_timeout,
            show_progress=show_progress,
            progress_callback=progress_callback,
        )
    except Exception as e:
        if _vision_not_supported_error(e):
            raise RuntimeError("LLM 伺服器不支援讀圖（需 vision 模型 + mmproj）。") from e
        raise

    merged: List[Dict[str, Optional[str]]] = []
    if show_progress:
        tqdm.write("  → 整份文件送 LLM 解析（股東 + 附近婚姻 + 全檔簽名）...")
    if progress_callback:
        progress_callback("parse", 1, 1)

    try:
        merged = llm_extract_shareholders_from_full_document(
            full_transcription,
            model=model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
        )
    except Exception as e:
        logging.warning("整份文件 LLM 解析失敗，改以規則解析: %s", e)
        if show_progress:
            tqdm.write(f"  ⚠ 整份 LLM 解析失敗，改規則: {e}")

    list_idx = index_shareholder_list_page(
        [records_from_transcribed_page_text(t) for t in page_texts],
        page_texts,
    )
    pdf_page = page_number_offset + list_idx + 1 if list_idx >= 0 else None
    page_records = [merged]

    if not merged:
        doc_sig = extract_signature_from_document_texts(page_texts)
        per_page = [
            records_from_transcribed_page_text(t, document_signature=doc_sig)
            for t in page_texts
        ]
        merged, pdf_page = merge_shareholder_records_across_pages(
            per_page, page_texts, page_number_offset=page_number_offset
        )
        if merged and doc_sig:
            merged = [{**r, "signature_type": doc_sig} for r in merged]
        page_records = per_page
        method_tag = "vision_document:fallback_rules"
        if not merged:
            return [], None, [], "vision_document:empty", full_transcription
    else:
        method_tag = "vision_document"

    return merged, pdf_page, page_records, method_tag, full_transcription


def parse_info_with_llm_vision(
    images: List[Image.Image],
    model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    max_width: int = 1400,
    jpeg_quality: int = 88,
    page_number_offset: int = 0,
    vision_max_tokens: int = 8192,
    vision_parallel: int = 1,
    llm_timeout: float = 600.0,
    show_progress: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    **_kwargs: Any,
) -> tuple[
    List[Dict[str, Optional[str]]],
    Optional[int],
    List[List[Dict[str, Optional[str]]]],
    str,
    str,
]:
    """視覺 LLM：逐頁轉錄 → 一次 LLM 解析股東／婚姻／配偶／簽名（規則 fallback）。"""
    return parse_info_with_llm_vision_document(
        images,
        model=model,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        max_width=max_width,
        jpeg_quality=jpeg_quality,
        page_number_offset=page_number_offset,
        vision_max_tokens=vision_max_tokens,
        vision_parallel=vision_parallel,
        llm_timeout=llm_timeout,
        show_progress=show_progress,
        progress_callback=progress_callback,
    )


def parse_info_with_llm(
    text: str,
    llm_provider: str = "openai",
    model: str = "gpt-4o-mini",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """
    方案 B：LLM 萃取（推薦，適合商業登記/混合格式掃描件）。
    """
    prompt = f"""
你是澳門/香港公司登記及商業登記（Commercial Registration / Registo Comercial）文件分析專家。
以下文字來自掃描件 OCR，可能含錯字、葡文、英文與中文混排。
若股東名字、婚姻狀況、簽名方式在文中出現多次，只取**最靠後（最接近文末）**那一組。

請從全文找出並填入 JSON（找不到填 null）：
1) shareholder_name：在標籤「股東 Sócio：」後擷取姓名，格式為「中文名 + 空格 + 外文名」
   - 範例：吳志偉 NG CHI WAI
   - 不要包含性別、婚姻、出資額等其他欄位
2) marital_status_or_spouse：在標籤「婚姻狀況 Estado civil：」後擷取；沒有該欄則 null
3) spouse_name：僅當婚姻為已婚時，在「配偶 Cônjuge：」後擷取姓名；未婚/離婚/無配偶欄則 null
4) signature_type：簽名方式（澳門商業登記中為「Forma de obrigar」）
   - 在標籤「簽名方式 Forma de obrigar：」之後擷取**整句中文說明**
   - 範例：壹名行政管理機關成員以公司名義作出
   - 不是親筆/蓋章/電子簽章等類型，而是公司對外具約束力的簽署方式描述

搜尋線索（標籤可能不完整）：
- 股東 Sócio：（優先，擷取冒號後整段姓名）
- 婚姻狀況 Estado civil：（優先）
- 簽名方式、Forma de obrigar（優先）

多名股東請用 shareholders 陣列，每位一個物件；只有一名時亦可。
只輸出一個 JSON，格式例如：
{{"shareholders": [{{"shareholder_name": "...", "marital_status_or_spouse": "...", "spouse_name": "...", "signature_type": "..."}}]}}

OCR_TEXT:
\"\"\"
{text[:20000]}
\"\"\"
"""

    if llm_provider == "openai":
        try:
            client = build_openai_client(llm_base_url=llm_base_url, llm_api_key=llm_api_key)
            base_url = llm_base_url or os.getenv("OPENAI_BASE_URL")

            # 內網 OpenAI 相容服務通常只支援 /v1/chat/completions
            if base_url:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                raw = (resp.choices[0].message.content or "").strip()
            else:
                try:
                    resp = client.responses.create(
                        model=model,
                        input=prompt,
                        temperature=0,
                    )
                    raw = resp.output_text.strip()
                except Exception:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                    )
                    raw = (resp.choices[0].message.content or "").strip()

            parsed = safe_json_load(raw)
            records = parse_shareholder_records_from_llm_data(parsed)
            if records:
                return records_to_combined_field_dict(records)
            return normalize_parsed_output(parsed)
        except Exception as e:
            raise RuntimeError(f"OpenAI LLM 解析失敗: {e}") from e

    if llm_provider == "anthropic":
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            msg = client.messages.create(
                model=model,
                max_tokens=512,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text.strip()
            parsed = safe_json_load(raw)
            records = parse_shareholder_records_from_llm_data(parsed)
            if records:
                return records_to_combined_field_dict(records)
            return normalize_parsed_output(parsed)
        except Exception as e:
            raise RuntimeError(f"Anthropic LLM 解析失敗: {e}") from e

    raise ValueError("llm_provider 必須為 openai 或 anthropic")


def safe_json_load(raw: str) -> Dict[str, Any]:
    """容錯 JSON 解析：允許 ```json 區塊與前後雜訊。"""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"shareholders": parsed}
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            return {"shareholders": parsed}
        return parsed
    raise json.JSONDecodeError("無法從 LLM 回覆解析 JSON", cleaned, 0)


def normalize_parsed_output(data: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """統一回傳欄位，避免模型欄位命名不一致；支援 shareholders 陣列（多名股東）。"""
    shareholders = data.get("shareholders")
    if isinstance(shareholders, list) and shareholders:
        parts: List[Dict[str, Optional[str]]] = []
        for item in shareholders:
            if isinstance(item, dict):
                row = normalize_parsed_output(item)
                if _fields_found(row):
                    parts.append(row)
        if parts:
            return {
                "shareholder_name": "；".join(
                    p["shareholder_name"] for p in parts if p.get("shareholder_name")
                )
                or None,
                "marital_status_or_spouse": "；".join(
                    p["marital_status_or_spouse"]
                    for p in parts
                    if p.get("marital_status_or_spouse")
                )
                or None,
                "signature_type": "；".join(
                    p["signature_type"] for p in parts if p.get("signature_type")
                )
                or None,
            }

    return {
        "shareholder_name": _to_opt_str(
            data.get("shareholder_name")
            or data.get("shareholder")
            or data.get("shareholder_names")
            or data.get("股東")
            or data.get("股東名字")
        ),
        "marital_status_or_spouse": _to_opt_str(
            data.get("marital_status_or_spouse")
            or data.get("marital_status")
            or data.get("婚姻狀況")
            or data.get("配偶狀況")
            or data.get("spouse_details")
            or data.get("spouse_name")
        ),
        "signature_type": _to_opt_str(
            data.get("signature_type")
            or data.get("signature_method")
            or data.get("signing_method")
            or data.get("簽名方式")
        ),
    }


def parse_document_fields(
    text: str,
    parse_mode: str,
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    page_texts: Optional[List[str]] = None,
) -> tuple[Dict[str, Optional[str]], str, Optional[int], List[Dict[str, Optional[str]]]]:
    """
    依模式萃取欄位。hybrid = 啟發式 + Regex，仍空則用 LLM。
    若提供 page_texts，多頁重複時只取最後一頁的股東清單。
    回傳 (欄位 dict, 方法標籤, PDF 頁碼, 股東記錄列表)。
    """
    info: Dict[str, Optional[str]] = {k: None for k in FIELD_KEYS}
    methods: List[str] = []
    per_page_records: Optional[List[List[Dict[str, Optional[str]]]]] = None
    merged_records: List[Dict[str, Optional[str]]] = []

    chosen_pdf_page: Optional[int] = None

    if parse_mode in ("regex", "hybrid") and page_texts:
        per_page_records = [parse_macau_br_records_from_page_text(p) for p in page_texts]
        merged_records, chosen_pdf_page = merge_shareholder_records_across_pages(
            per_page_records, page_texts
        )
        info = records_to_combined_field_dict(merged_records) if merged_records else {k: None for k in FIELD_KEYS}
        if _fields_found(info):
            page_no = chosen_pdf_page or len(page_texts)
            methods.append(f"heuristic+regex:last_page({len(merged_records)}人,p{page_no})")

    if parse_mode in ("regex", "hybrid") and not page_texts:
        info = _merge_extracted(info, parse_info_with_heuristics(text))
        info = _merge_extracted(info, parse_info_with_regex(text))
        if _fields_found(info):
            methods.append("heuristic+regex")

    if parse_mode == "llm":
        llm_text = text
        if page_texts and per_page_results is None:
            per_page_results = [parse_macau_br_fields_from_page_text(p) for p in page_texts]
        if page_texts:
            per_page_records = [parse_macau_br_records_from_page_text(p) for p in page_texts]
            last_i = index_last_shareholder_page(per_page_records, page_texts)
            llm_text = page_texts[last_i] if last_i >= 0 else page_texts[-1]
        info = parse_info_with_llm(
            llm_text,
            llm_provider=llm_provider,
            model=llm_model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
        )
        merged_records = dict_to_shareholder_records(info)
        info = records_to_combined_field_dict(merged_records) if merged_records else info
        return info, "llm:last_page" if page_texts else "llm", chosen_pdf_page, merged_records

    if parse_mode == "hybrid" and not _fields_found(info):
        try:
            if page_texts:
                if per_page_records is None:
                    per_page_records = [parse_macau_br_records_from_page_text(p) for p in page_texts]
                last_i = index_last_shareholder_page(per_page_records, page_texts)
                llm_text = page_texts[last_i] if last_i >= 0 else page_texts[-1]
            else:
                llm_text = text
            llm_info = parse_info_with_llm(
                llm_text,
                llm_provider=llm_provider,
                model=llm_model,
                llm_base_url=llm_base_url,
                llm_api_key=llm_api_key,
            )
            llm_records = dict_to_shareholder_records(llm_info)
            if page_texts and per_page_records and merged_records:
                last_i = index_last_shareholder_page(per_page_records, page_texts)
                for i, rec in enumerate(merged_records):
                    if i >= len(llm_records):
                        break
                    for key in FIELD_KEYS:
                        if not rec.get(key) and llm_records[i].get(key):
                            rec[key] = llm_records[i][key]
            elif llm_records:
                merged_records = llm_records
            info = records_to_combined_field_dict(merged_records) if merged_records else llm_info
            methods.append("llm:last_page" if page_texts else "llm")
        except Exception as e:
            logging.warning("hybrid 模式 LLM 萃取失敗: %s", e)
            methods.append(f"llm_failed:{e}")

    if parse_mode in ("regex", "hybrid") and not page_texts and _fields_found(info):
        merged_records = dict_to_shareholder_records(info)

    if parse_mode == "regex" and not methods:
        methods.append("regex")

    return info, "+".join(methods) if methods else parse_mode, chosen_pdf_page, merged_records


def save_ocr_text_file(text: str, file_path: Path, output_dir: Path) -> Path:
    """將完整 OCR 文本存檔，方便人工核對。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{file_path.stem}_ocr.txt"
    out_path.write_text(text, encoding="utf-8")
    return out_path


_EMPTY_FIELD_MARKERS = frozenset(
    {
        "null",
        "none",
        "n/a",
        "na",
        "nil",
        "無",
        "没有",
        "沒有",
        "不適用",
        "不适用",
        "-",
        "—",
        "/",
        "不詳",
        "不详",
    }
)


def clean_optional_field(value: Any) -> Optional[str]:
    """無有效內容時回傳 None（Excel 留空）。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() in _EMPTY_FIELD_MARKERS or text in _EMPTY_FIELD_MARKERS:
        return None
    return text


def _to_opt_str(value: Any) -> Optional[str]:
    return clean_optional_field(value)


def sanitize_filename_part(name: str, max_len: int = 100) -> str:
    """清理檔名片段，避免 Windows 不允許的字元。"""
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._")
    return cleaned or "document"


def build_output_path(
    output: Optional[str],
    output_dir: str,
    output_name: str,
    add_timestamp: bool = True,
    source_label: Optional[str] = None,
) -> Path:
    """
    組合輸出路徑；可加入來源掃描檔名與日期時間。
    例：股東解析結果 + BSA-ET-2025-60403 + 時間
        -> 股東解析結果_BSA-ET-2025-60403_20260601_153045.xlsx
    """
    if output:
        path = Path(output)
    else:
        path = Path(output_dir) / output_name

    name_parts = [path.stem]
    if source_label:
        name_parts.append(sanitize_filename_part(source_label))
    if add_timestamp:
        name_parts.append(datetime.now().strftime("%Y%m%d_%H%M%S"))

    if len(name_parts) > 1 or add_timestamp or source_label:
        path = path.with_name(f"{'_'.join(name_parts)}{path.suffix}")

    return path


def split_multi_field_values(value: Optional[str]) -> List[str]:
    """將欄位內以 ;、； 或換行分隔的多個值拆成列表。"""
    if not value:
        return []
    if "\x1e" in value:
        return [p.strip() for p in value.split("\x1e")]
    parts = re.split(r"[;；\r\n]+", value)
    cleaned = [p.strip() for p in parts if p.strip()]
    if len(cleaned) <= 1:
        return cleaned
    extra: List[str] = []
    for p in cleaned:
        sub = re.split(r"\s+(?=\d+\)\s*)", p)
        for s in sub:
            s = s.strip()
            if s and s not in extra:
                extra.append(s)
    return extra if len(extra) > len(cleaned) else cleaned


def _empty_excel_row() -> Dict[str, str]:
    return {col: "" for col in EXCEL_COLUMN_ORDER}


def record_to_excel_row(rec: Dict[str, Optional[str]]) -> Dict[str, str]:
    """單筆股東記錄 → Excel 四欄。"""
    row = _normalize_record(rec)
    return {
        "股東名字": clean_optional_field(row.get("shareholder_name")) or "",
        "配偶狀況": clean_optional_field(row.get("marital_status_or_spouse")) or "",
        "配偶名字": clean_optional_field(row.get("spouse_name")) or "",
        "簽名方式": clean_optional_field(row.get("signature_type")) or "",
    }


def fields_dict_to_excel_rows(
    shareholder_name: Optional[str],
    marital_status_or_spouse: Optional[str],
    signature_type: Optional[str],
    spouse_name: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    多名股東時每位一行；婚姻狀況、配偶名字、簽名方式僅在該行有資料時才填，沒有則留空。
    """
    records = dict_to_shareholder_records(
        {
            "shareholder_name": shareholder_name,
            "marital_status_or_spouse": marital_status_or_spouse,
            "signature_type": signature_type,
            "spouse_name": spouse_name,
        }
    )
    if records:
        return [record_to_excel_row(r) for r in records]

    names = split_multi_field_values(clean_optional_field(shareholder_name) or "")
    maritals = split_multi_field_values(clean_optional_field(marital_status_or_spouse) or "")
    sigs = split_multi_field_values(clean_optional_field(signature_type) or "")
    spouses = split_multi_field_values(clean_optional_field(spouse_name) or "")

    row_count = len(names) if names else max(len(maritals), len(sigs), 0)
    if row_count == 0:
        return [_empty_excel_row()]

    def _cell(values: List[str], index: int) -> str:
        if not values or index >= len(values):
            return ""
        return values[index]

    rows: List[Dict[str, str]] = []
    for i in range(row_count):
        m_val = _cell(maritals, i)
        s_val = _cell(spouses, i) or (_cell(spouses, 0) if len(spouses) == 1 else "")
        if not is_married_marital_status(m_val):
            s_val = ""
        rows.append(
            {
                "股東名字": names[i] if i < len(names) else "",
                "配偶狀況": m_val,
                "配偶名字": s_val,
                "簽名方式": _cell(sigs, i),
            }
        )
    return rows


def records_to_excel_row_dicts(
    records: List[Dict[str, Optional[str]]],
) -> List[Dict[str, str]]:
    """由股東記錄列表直接產生 Excel 行（避免合併再拆分丟失欄位）。"""
    if not records:
        return [_empty_excel_row()]
    return [record_to_excel_row(r) for r in records]


def results_to_summary_dataframe(results: List[ParsedResult]) -> pd.DataFrame:
    """四欄簡表；多名股東時自動每人一行。"""
    rows: List[Dict[str, str]] = []
    for r in results:
        if r.shareholder_rows:
            rows.extend(r.shareholder_rows)
        else:
            rows.extend(
                fields_dict_to_excel_rows(
                    r.shareholder_name,
                    r.marital_status_or_spouse,
                    r.signature_type,
                )
            )
    return pd.DataFrame(rows, columns=EXCEL_COLUMN_ORDER)


def _output_path_for_input_file(
    file_path: Path,
    output: Optional[str],
    output_dir: str,
    output_name: str,
    add_timestamp: bool,
    total_files: int,
) -> Path:
    """每個輸入掃描檔對應一個 Excel（檔名含原檔名）。"""
    if output and total_files == 1:
        path = Path(output)
        if add_timestamp:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            return path.with_name(f"{path.stem}_{ts}{path.suffix}")
        return path
    if output and total_files > 1:
        logging.warning("--output 僅適用單一檔案；多檔時改為每檔各輸出一個 Excel")
    return build_output_path(
        output=None,
        output_dir=output_dir,
        output_name=output_name,
        add_timestamp=add_timestamp,
        source_label=file_path.stem,
    )


def save_to_excel(
    results: List[ParsedResult],
    output_path: Path,
    full_output: bool = False,
) -> None:
    """輸出為 Excel 或 CSV；預設四欄：股東名字、配偶狀況、配偶名字、簽名方式。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if full_output:
        df = pd.DataFrame([asdict(r) for r in results])
    else:
        df = results_to_summary_dataframe(results)

    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(output_path, index=False)


def process_documents(
    input_dir: Path,
    output_dir: str,
    output_name: str,
    output: Optional[str],
    add_timestamp: bool,
    parse_mode: str,
    ocr_engine: str,
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str],
    llm_api_key: Optional[str],
    poppler_path: Optional[str],
    tesseract_cmd: Optional[str],
    show_progress: bool = True,
    dpi: int = 300,
    max_pages: Optional[int] = None,
    max_width: int = 0,
    pdf_threads: int = 2,
    use_gpu: bool = False,
    pdf_backend: str = "auto",
    use_ocr_cache: bool = False,
    ocr_cache_dir: Optional[Path] = None,
    save_ocr_text: bool = True,
    ocr_text_dir: Optional[Path] = None,
    full_output: bool = False,
    vision_fallback_ocr: bool = True,
    vision_max_width: int = 1400,
    vision_jpeg_quality: int = 88,
    vision_max_tokens: int = 8192,
    vision_parallel: int = 1,
    llm_timeout: float = 600.0,
    page_start: int = 1,
) -> None:
    """主流程：讀檔 -> OCR 或視覺 LLM -> 萃取 -> 匯出。"""
    pipeline_start = time.perf_counter()
    files = list_input_files(input_dir)
    if not files:
        logging.warning("資料夾內沒有可處理檔案: %s", input_dir)
        return

    total_files = len(files)
    if show_progress:
        tqdm.write(f"共 {total_files} 個檔案待處理")

    vision_mode_enabled = parse_mode == "vision"
    easyocr_reader = None

    def _ensure_easyocr(force: bool = False) -> None:
        nonlocal easyocr_reader
        if easyocr_reader is not None:
            return
        if not force and ocr_engine != "easyocr":
            return
        if show_progress:
            tqdm.write("正在載入 EasyOCR 模型（視覺補強或 OCR 模式）...")
        easyocr_reader = easyocr.Reader(["ch_tra", "en"], gpu=use_gpu)
        if show_progress:
            tqdm.write("EasyOCR 模型載入完成")

    if not vision_mode_enabled and ocr_engine == "easyocr":
        if show_progress:
            tqdm.write("正在載入 EasyOCR 模型（首次較久，請稍候）...")
        # 支援繁中 + 英文
        easyocr_reader = easyocr.Reader(["ch_tra", "en"], gpu=use_gpu)
        if use_gpu:
            msg = "已啟用 GPU 加速（需 NVIDIA + CUDA）"
            (tqdm.write if show_progress else logging.info)(msg)
        if show_progress:
            tqdm.write("EasyOCR 模型載入完成")
    elif vision_mode_enabled and show_progress:
        par_note = (
            f"，並行 {vision_parallel} 頁" if vision_parallel > 1 else ""
        )
        tqdm.write(
            f"視覺模式（逐頁轉錄{par_note}）→ LLM 依全文找股東／婚姻／簽名（{llm_model} @ "
            f"{normalize_llm_base_url(llm_base_url) or '官方 API'}）"
        )

    saved_outputs: List[Path] = []

    page_counts = [
        estimate_pages_to_process(
            f,
            max_pages=max_pages,
            page_start=page_start,
            poppler_path=poppler_path,
            pdf_backend=pdf_backend,
        )
        for f in files
    ]
    steps_per_file = [2 * n + 1 for n in page_counts]
    file_step_offsets: List[int] = []
    total_steps = 0
    for step_count in steps_per_file:
        file_step_offsets.append(total_steps)
        total_steps += step_count

    overall_pbar: Any = (
        tqdm(total=total_steps, desc="整體進度", unit="步") if show_progress else None
    )

    for file_idx, file_path in enumerate(files, start=1):
        file_offset = file_step_offsets[file_idx - 1]
        n_pages_est = page_counts[file_idx - 1]
        file_step_total = steps_per_file[file_idx - 1]

        def _progress_cb(stage: str, current: int, total: int) -> None:
            if overall_pbar is None:
                return
            labels = {
                "pdf": "轉圖",
                "ocr": "OCR",
                "transcribe": "轉錄",
                "parse": "解析",
            }
            stage_label = labels.get(stage, stage)
            if stage == "pdf":
                overall_pbar.n = file_offset + current
            elif stage in ("transcribe", "ocr"):
                overall_pbar.n = file_offset + n_pages_est + current
            elif stage == "parse":
                overall_pbar.n = file_offset + 2 * n_pages_est
            short_name = (
                file_path.name if len(file_path.name) <= 22 else file_path.name[:19] + "..."
            )
            overall_pbar.set_postfix(
                檔案=f"{file_idx}/{total_files}",
                步=f"{overall_pbar.n}/{total_steps}",
                階段=f"{stage_label} {current}/{total}",
                名稱=short_name,
                refresh=False,
            )
            overall_pbar.refresh()

        if overall_pbar is not None:
            short_name = (
                file_path.name if len(file_path.name) <= 22 else file_path.name[:19] + "..."
            )
            overall_pbar.set_postfix(
                檔案=f"{file_idx}/{total_files}",
                步=f"{file_offset}/{total_steps}",
                階段="準備",
                名稱=short_name,
                refresh=False,
            )
            overall_pbar.refresh()

        if show_progress:
            tqdm.write(f"\n[{file_idx}/{total_files}] 開始處理: {file_path.name}")
        else:
            logging.info("處理中 (%d/%d): %s", file_idx, total_files, file_path.name)

        try:
            text = ""
            info: Dict[str, Optional[str]] = {
                "shareholder_name": None,
                "marital_status_or_spouse": None,
                "signature_type": None,
            }
            method_used = parse_mode
            vision_failed = False
            attempt_vision = vision_mode_enabled
            page_texts: Optional[List[str]] = None
            chosen_pdf_page: Optional[int] = None
            merged_records: List[Dict[str, Optional[str]]] = []
            shareholder_rows: Optional[List[Dict[str, str]]] = None

            if attempt_vision:
                if show_progress:
                    if page_start > 1:
                        tqdm.write(f"  → PDF 轉圖（dpi={dpi}，從第 {page_start} 頁起）...")
                    else:
                        tqdm.write(f"  → PDF 轉圖（dpi={dpi}，全部頁面）...")
                try:
                    doc_images = get_document_images(
                        file_path=file_path,
                        poppler_path=poppler_path,
                        dpi=dpi,
                        max_pages=max_pages,
                        pdf_threads=pdf_threads,
                        show_progress=show_progress,
                        progress_callback=_progress_cb if overall_pbar else None,
                        pdf_backend=pdf_backend,
                        page_start=page_start,
                    )
                    if show_progress:
                        tqdm.write(
                            f"  → 共 {len(doc_images)} 頁，逐頁轉錄後解析（vision document）..."
                        )
                    t0 = time.perf_counter()
                    (
                        merged_records,
                        chosen_pdf_page,
                        vision_page_records,
                        method_used,
                        full_transcription,
                    ) = parse_info_with_llm_vision(
                        doc_images,
                        model=llm_model,
                        llm_base_url=llm_base_url,
                        llm_api_key=llm_api_key,
                        max_width=vision_max_width,
                        jpeg_quality=vision_jpeg_quality,
                        page_number_offset=page_start - 1,
                        vision_max_tokens=vision_max_tokens,
                        vision_parallel=vision_parallel,
                        llm_timeout=llm_timeout,
                        show_progress=show_progress,
                        progress_callback=_progress_cb if overall_pbar else None,
                    )
                    info = records_to_combined_field_dict(merged_records)
                    shareholder_rows = records_to_excel_row_dicts(merged_records)
                    elapsed = time.perf_counter() - t0
                    text = full_transcription.strip() or (
                        f"[VISION_LLM] {len(doc_images)} pages, {elapsed:.1f}s"
                    )
                    if show_progress:
                        tqdm.write(f"  ✓ 視覺 LLM 完成（{elapsed:.1f} 秒，{method_used}）")
                        if records_need_field_enrich(merged_records):
                            tqdm.write(
                                "  ⚠ 仍缺配偶狀況或簽名方式：請確認伺服器為視覺模型、"
                                "或提高 --vision_max_width / --dpi"
                            )
                        if len(doc_images) > 1:
                            end_p = page_start + len(doc_images) - 1
                            tqdm.write(
                                f"  → 共 {len(doc_images)} 頁（PDF 第 {page_start}～{end_p} 頁）"
                                "；採用最後一個「≥2人」股東清單頁"
                            )
                except Exception as ve:
                    vision_failed = True
                    logging.warning("視覺 LLM 失敗: %s", ve)
                    if show_progress:
                        tqdm.write(f"  ⚠ 視覺 LLM 失敗: {ve}")
                    if not vision_fallback_ocr:
                        raise
                    if show_progress:
                        tqdm.write("  → 改回本機 OCR + hybrid 萃取...")
                    attempt_vision = False

            if not attempt_vision:
                _ensure_easyocr()
                page_texts = extract_page_texts_from_file(
                    file_path=file_path,
                    ocr_engine=ocr_engine,
                    easyocr_reader=easyocr_reader,
                    poppler_path=poppler_path,
                    tesseract_cmd=tesseract_cmd,
                    show_progress=show_progress,
                    dpi=dpi,
                    max_pages=max_pages,
                    max_width=max_width,
                    pdf_threads=pdf_threads,
                    progress_callback=_progress_cb if overall_pbar else None,
                    pdf_backend=pdf_backend,
                    use_ocr_cache=use_ocr_cache,
                    ocr_cache_dir=ocr_cache_dir,
                )
                text = "\n\n".join(page_texts).strip()

            ocr_path: Optional[str] = None
            if save_ocr_text and ocr_text_dir is not None and text.strip():
                ocr_path = str(save_ocr_text_file(text, file_path, ocr_text_dir))

            if not attempt_vision and not text.strip():
                result = ParsedResult(
                    file_name=file_path.name,
                    method=parse_mode,
                    shareholder_name=None,
                    marital_status_or_spouse=None,
                    signature_type=None,
                    raw_text_preview="",
                    ocr_text_path=ocr_path,
                    extraction_notes="OCR 無文字輸出",
                    error="OCR 無文字輸出",
                )
                file_output = _output_path_for_input_file(
                    file_path=file_path,
                    output=output,
                    output_dir=output_dir,
                    output_name=output_name,
                    add_timestamp=add_timestamp,
                    total_files=total_files,
                )
                save_to_excel([result], file_output, full_output=full_output)
                saved_outputs.append(file_output)
                if show_progress:
                    tqdm.write(f"  ✗ 略過（無 OCR 文字），已寫入: {file_output.name}")
                continue

            if not attempt_vision:
                if show_progress:
                    tqdm.write(f"  → 萃取資訊中（{parse_mode if not vision_failed else 'hybrid'}）...")
                if overall_pbar is not None:
                    _progress_cb("parse", 1, 1)
                info, method_used, doc_chosen_page, merged_records = parse_document_fields(
                    text=text,
                    parse_mode=parse_mode if not vision_failed else "hybrid",
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_base_url=llm_base_url,
                    llm_api_key=llm_api_key,
                    page_texts=page_texts,
                )
                shareholder_rows = records_to_excel_row_dicts(merged_records)
                if doc_chosen_page is not None:
                    chosen_pdf_page = doc_chosen_page
                if vision_failed:
                    method_used = f"vision_failed→{method_used}"

            notes = diagnose_ocr_for_target_fields(text, max_pages) if text and not text.startswith("[VISION_LLM]") else ""
            if chosen_pdf_page is not None and _fields_found(info):
                n_rows = len(split_multi_field_values(info.get("shareholder_name")))
                notes = (
                    notes + f"；已採 PDF 第 {chosen_pdf_page} 頁股東清單（共 {n_rows} 人，略過較前頁）"
                ).strip("；")
            if use_ocr_cache and not attempt_vision:
                notes = (notes + "；已使用 OCR 快取，若曾用 --quick/--max_pages 請刪除 ocr_cache 後重跑").strip("；")
            if vision_failed:
                notes = (notes + "；視覺 LLM 不支援讀圖，已改 OCR").strip("；")
            if not _fields_found(info):
                notes = (notes + "；未能自動萃取，請開啟 ocr_text 檔人工核對或改用 --parse_mode hybrid").strip("；")

            result = ParsedResult(
                file_name=file_path.name,
                method=method_used,
                shareholder_name=info.get("shareholder_name"),
                marital_status_or_spouse=info.get("marital_status_or_spouse"),
                signature_type=info.get("signature_type"),
                raw_text_preview=text[:500].replace("\n", " "),
                ocr_text_path=ocr_path,
                extraction_notes=notes or None,
                error=None,
                shareholder_rows=shareholder_rows,
            )
            file_output = _output_path_for_input_file(
                file_path=file_path,
                output=output,
                output_dir=output_dir,
                output_name=output_name,
                add_timestamp=add_timestamp,
                total_files=total_files,
            )
            save_to_excel([result], file_output, full_output=full_output)
            saved_outputs.append(file_output)
            if show_progress:
                tqdm.write(f"  ✓ 完成: {file_path.name} → {file_output.name}")
        except Exception as e:
            logging.exception("處理失敗: %s", file_path.name)
            result = ParsedResult(
                file_name=file_path.name,
                method=parse_mode,
                shareholder_name=None,
                marital_status_or_spouse=None,
                signature_type=None,
                raw_text_preview="",
                ocr_text_path=None,
                extraction_notes=None,
                error=str(e),
            )
            file_output = _output_path_for_input_file(
                file_path=file_path,
                output=output,
                output_dir=output_dir,
                output_name=output_name,
                add_timestamp=add_timestamp,
                total_files=total_files,
            )
            save_to_excel([result], file_output, full_output=full_output)
            saved_outputs.append(file_output)
            if show_progress:
                tqdm.write(f"  ✗ 失敗: {file_path.name} | {e}")
        finally:
            if overall_pbar is not None:
                overall_pbar.n = file_offset + file_step_total
                overall_pbar.refresh()

    elapsed_total = time.perf_counter() - pipeline_start
    if show_progress:
        tqdm.write(f"\n全部完成！共輸出 {len(saved_outputs)} 個 Excel 至 {output_dir}")
        for p in saved_outputs:
            tqdm.write(f"  · {p.name}")
        tqdm.write(f"總耗時: {elapsed_total / 60:.1f} 分鐘（{elapsed_total:.0f} 秒）")
    logging.info(
        "完成，共 %d 個輸出檔 | 總耗時 %.0f 秒",
        len(saved_outputs),
        elapsed_total,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="掃描文件解析：OCR + Regex/LLM + Excel 匯出")
    parser.add_argument("--input_dir", type=str, default="input_docs", help="輸入資料夾路徑")
    parser.add_argument("--output", type=str, default=None, help="輸出檔案完整路徑（可選）")
    parser.add_argument("--output_dir", type=str, default="output_files", help="輸出資料夾（預設集中在同一資料夾）")
    parser.add_argument(
        "--output_name",
        type=str,
        default="output.xlsx",
        help="輸出檔名（會自動加上掃描檔名與日期時間）",
    )
    parser.add_argument(
        "--no_timestamp",
        action="store_true",
        help="不在檔名加日期時間（預設每次會加，避免覆蓋）",
    )
    parser.add_argument(
        "--parse_mode",
        choices=["regex", "llm", "hybrid", "vision"],
        default="hybrid",
        help="萃取模式：hybrid=規則+LLM、vision=LLM直接讀圖(需伺服器支援)、llm/regex=見說明",
    )
    parser.add_argument(
        "--test_vision",
        action="store_true",
        help="只測試 LLM 是否支援圖片輸入後結束（需 --llm_base_url 與 --llm_model）",
    )
    parser.add_argument(
        "--list_models",
        action="store_true",
        help="列出伺服器可用模型 ID 後結束",
    )
    parser.add_argument(
        "--no_vision_fallback",
        action="store_true",
        help="vision 模式失敗時不要改回 OCR",
    )
    parser.add_argument(
        "--page_start",
        type=int,
        default=1,
        help="從第 N 頁開始處理（預設 1=全部頁面；僅需略過前幾頁時可設 4）",
    )
    parser.add_argument(
        "--vision_max_width",
        type=int,
        default=2000,
        help="視覺模式 JPEG 最大寬度（愈大愈易讀到小字，建議 2000）",
    )
    parser.add_argument(
        "--vision_max_tokens",
        type=int,
        default=8192,
        help="視覺 LLM 每頁轉錄最大輸出 token（建議 8192）",
    )
    parser.add_argument(
        "--vision_parallel",
        type=int,
        default=1,
        help="視覺轉錄同時請求頁數（預設 1=逐頁；2～3 可加速，需伺服器支援並行）",
    )
    parser.add_argument(
        "--llm_timeout",
        type=float,
        default=600.0,
        help="單次 LLM HTTP 逾時秒數（預設 600；等待中每 30 秒提示）",
    )
    parser.add_argument("--ocr_engine", choices=["easyocr", "tesseract"], default="easyocr", help="OCR 引擎")
    parser.add_argument("--llm_provider", choices=["openai", "anthropic"], default="openai", help="LLM 提供商")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="LLM 模型名稱（內網服務請改為實際模型名）")
    parser.add_argument(
        "--llm_base_url",
        type=str,
        default=None,
        help="OpenAI 相容 API 位址，如 http://172.18.20.17:8000/v1（也可用環境變數 OPENAI_BASE_URL）",
    )
    parser.add_argument(
        "--llm_api_key",
        type=str,
        default=None,
        help="API 金鑰（內網若不需可填 local；也可用 OPENAI_API_KEY）",
    )
    parser.add_argument("--poppler_path", type=str, default=None, help="Poppler bin 路徑（Windows 常需要）")
    parser.add_argument("--tesseract_cmd", type=str, default=None, help="tesseract.exe 路徑（Windows 可指定）")
    parser.add_argument(
        "--no_progress",
        action="store_true",
        help="關閉進度條顯示",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PDF 轉圖 DPI（愈低愈快，建議 150）")
    parser.add_argument("--max_pages", type=int, default=None, help="每份 PDF 只處理前 N 頁")
    parser.add_argument("--max_width", type=int, default=0, help="OCR 前縮圖最大寬度（如 1600，0=不縮）")
    parser.add_argument("--pdf_threads", type=int, default=2, help="PDF 轉圖執行緒數")
    parser.add_argument("--use_gpu", action="store_true", help="EasyOCR 使用 GPU（需 NVIDIA CUDA）")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="快速模式：dpi=150、max_width=1600、pdf_threads=4",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="極速模式：dpi=120、max_width=1200、預設前5頁、PyMuPDF、OCR快取",
    )
    parser.add_argument(
        "--pdf_backend",
        choices=["auto", "pymupdf", "poppler"],
        default="auto",
        help="PDF 轉圖引擎（auto 優先 PyMuPDF）",
    )
    parser.add_argument(
        "--use_ocr_cache",
        action="store_true",
        help="啟用 OCR 快取（同檔案重跑可跳過 OCR）",
    )
    parser.add_argument(
        "--no_save_ocr_text",
        action="store_true",
        help="不儲存完整 OCR 文本（預設會存到 output_files/ocr_text）",
    )
    parser.add_argument(
        "--full_output",
        action="store_true",
        help="主 Excel 含全部欄位（預設主表僅三欄；除錯檔仍會另存）",
    )
    return parser


def main() -> None:
    setup_logger()
    parser = build_arg_parser()
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    if args.list_models:
        try:
            ids = list_server_model_ids(args.llm_base_url, args.llm_api_key)
            print("伺服器模型列表：")
            for mid in ids:
                tag = " [vision?]" if is_likely_vision_model(mid) else ""
                print(f"  {mid}{tag}")
        except Exception as e:
            print(f"[ERROR] 無法列出模型: {e}")
        return

    llm_model = args.llm_model
    if args.parse_mode == "vision" and llm_model == "gpt-4o-mini":
        llm_model = "Qwen3.6-35B-A3B-UD-Q4_K_M-no-reasoning.gguf"

    if args.test_vision:
        ok = test_llm_vision(
            llm_model=llm_model,
            llm_base_url=args.llm_base_url,
            llm_api_key=args.llm_api_key,
        )
        print("視覺 LLM：可用 [OK]" if ok else "視覺 LLM：不可用 [FAIL]（請在 Web UI 載入 Qwen2.5-VL）")
        return

    dpi = args.dpi
    max_width = args.max_width
    pdf_threads = args.pdf_threads
    max_pages = args.max_pages
    pdf_backend = args.pdf_backend
    use_ocr_cache = args.use_ocr_cache

    vision_max_width = args.vision_max_width
    vision_max_tokens = args.vision_max_tokens
    vision_parallel = max(1, args.vision_parallel)
    if args.fast:
        dpi = 150
        max_width = 1600 if max_width == 0 else max_width
        pdf_threads = max(pdf_threads, 4)
        vision_max_width = min(vision_max_width, 1800)
        vision_max_tokens = min(vision_max_tokens, 4096)
        vision_parallel = max(vision_parallel, 2)
        logging.info(
            "已啟用 --fast：dpi=150, vision_max_width=%s, vision_parallel=%s",
            vision_max_width,
            vision_parallel,
        )

    if args.quick:
        dpi = 120
        max_width = 1200 if max_width == 0 else max_width
        pdf_threads = max(pdf_threads, 4)
        if max_pages is None:
            max_pages = 5
        pdf_backend = "auto"
        use_ocr_cache = True
        logging.info(
            "已啟用 --quick：dpi=120, max_width=%s, max_pages=%s, OCR快取=開",
            max_width,
            max_pages,
        )

    ocr_cache_dir = Path("ocr_cache") if use_ocr_cache else None
    save_ocr_text = not args.no_save_ocr_text
    ocr_text_dir = Path(args.output_dir) / "ocr_text" if save_ocr_text else None

    try:
        if not input_dir.exists():
            raise FileNotFoundError(f"找不到輸入資料夾: {input_dir}")

        process_documents(
            input_dir=input_dir,
            output_dir=args.output_dir,
            output_name=args.output_name,
            output=args.output,
            add_timestamp=not args.no_timestamp,
            parse_mode=args.parse_mode,
            ocr_engine=args.ocr_engine,
            llm_provider=args.llm_provider,
            llm_model=llm_model,
            llm_base_url=args.llm_base_url,
            llm_api_key=args.llm_api_key,
            poppler_path=args.poppler_path,
            tesseract_cmd=args.tesseract_cmd,
            show_progress=not args.no_progress,
            dpi=dpi,
            max_pages=max_pages,
            max_width=max_width,
            pdf_threads=pdf_threads,
            use_gpu=args.use_gpu,
            pdf_backend=pdf_backend,
            use_ocr_cache=use_ocr_cache,
            ocr_cache_dir=ocr_cache_dir,
            save_ocr_text=save_ocr_text,
            ocr_text_dir=ocr_text_dir,
            full_output=args.full_output,
            vision_fallback_ocr=not args.no_vision_fallback,
            vision_max_width=vision_max_width,
            vision_jpeg_quality=88,
            vision_max_tokens=vision_max_tokens,
            vision_parallel=vision_parallel,
            llm_timeout=args.llm_timeout,
            page_start=max(1, args.page_start),
        )
    except Exception as e:
        logging.exception("主流程失敗")
        print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
