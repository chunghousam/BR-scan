# 掃描商業登記解析 — 流程說明

<!-- AUTO-DOC: 本文件描述目前實作流程；修改 extract_pdf.py、run.bat、run.ps1 的解析管線時請同步更新此檔。 -->

**最後與程式對齊：** 2026-06-02 · Excel 四欄（含配偶名字）

---

## 專案用途

從澳門**商業登記書面報告**（掃描 PDF 或圖片）自動萃取股東資料，匯出 Excel。主表四欄：

| Excel 欄名 | 對應文件欄位 | 說明 |
|------------|--------------|------|
| 股東名字 | `股東 Sócio：` 後 | 格式：`中文名 + 空格 + 外文名`（例：吳志偉 NG CHI WAI） |
| 配偶狀況 | `婚姻狀況 Estado civil：` 後 | **婚姻狀況**（例：已婚 casado） |
| 配偶名字 | `配偶 Cônjuge：` 後 | **僅已婚**且文件有寫配偶時才填；未婚或無配偶欄則留空 |
| 簽名方式 | `簽名方式 Forma de obrigar：` 後 | 整句中文說明（例：壹名行政管理機關成員以公司名義作出） |

**業務規則（程式內建）：**

- 多名股東 → Excel **多列**（每人一列）。
- 找不到欄位 → **留空**，不填 `null`、不猜測。
- **配偶名字**：僅婚姻為已婚時擷取；已婚但文件未列配偶則留空。
- **簽名方式**通常全份文件一句，複製到每位股東列。
- 多頁皆有股東清單時：採「**股東及股**」區段內、以 **1) 2) …** 編號的正式清單；若多段則取**最後一段**且該段至少 2 名編號股東的頁（見 `index_shareholder_list_page`）。轉股附註中的「股東 Sócio」不計入清單人數。

---

## 目錄結構

```
scan BR Form/
├── input_docs/          ← 放入待處理 PDF／圖片
├── output_files/        ← 輸出 Excel
│   └── ocr_text/        ← 整份視覺轉錄文字（除錯、人工核對）
├── extract_pdf.py       ← 主程式
├── run.bat              ← Windows 一鍵執行（目前預設參數）
├── run.ps1              ← PowerShell 版（可選）
├── requirements.txt
├── README.md            ← Markdown 流程說明
└── 流程說明.html        ← HTML 流程說明（瀏覽器開啟）
```

---

## 快速開始

1. 安裝依賴：`pip install -r requirements.txt`
2. Windows 需 **Poppler**（PDF 轉圖）；`run.bat` 內已設定 `poppler_path`。
3. 內網 **llama.cpp**（或 OpenAI 相容 API）需載入**視覺模型 + mmproj**。
4. 掃描檔放入 `input_docs/`，雙擊 **`run.bat`**。

輸出檔名範例：`output_files/股東解析結果_{原檔名}_{時間戳}.xlsx`

---

## 目前預設流程（`run.bat`）

```mermaid
flowchart TD
    A[input_docs 內 PDF/圖片] --> B[PDF 轉圖 DPI 200]
    B --> C[逐頁視覺 LLM 轉錄]
    C --> D[合併全文 + 存 ocr_text]
    D --> E[一次文字 LLM 解析 JSON]
    E --> F{解析成功?}
    F -->|是| G[整理欄位 → Excel 多列]
    F -->|否| H[規則解析 fallback]
    H --> G
```
