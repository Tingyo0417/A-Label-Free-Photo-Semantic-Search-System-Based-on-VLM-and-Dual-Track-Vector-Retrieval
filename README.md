# 基於 VLM 與雙軌向量檢索的無標籤照片語意搜尋系統

本專案讓使用者以中文或英文自然語言搜尋照片，例如：

- 「一隻狗在草地上奔跑」
- 「兩個人在戶外聊天」
- 「穿紅色衣服的小孩」

系統不需要人工逐張建立標籤，而是同時使用「圖片描述語意」與「CLIP 圖文對齊」兩條檢索路徑，再融合兩邊排名，提升情境、物件與動作查詢的涵蓋率。

## 系統架構

```mermaid
flowchart LR
    I[相簿圖片] --> C{描述來源}
    C -->|Flickr8k 快速模式| FC[既有 captions]
    C -->|自有照片| VLM[Qwen2.5-VL 圖片描述]
    FC --> SE[Qwen3 文字向量]
    VLM --> SE
    SE --> SDB[(Semantic ChromaDB)]

    I --> CI[CLIP 圖片編碼器]
    CI --> VDB[(Visual ChromaDB)]

    Q[自然語言查詢] --> QE[Qwen3 查詢向量]
    Q --> QT[Multilingual CLIP 文字編碼器]
    QE --> SDB
    QT --> VDB
    SDB --> RRF[RRF 排名融合]
    VDB --> RRF
    RRF --> UI[Gradio 搜尋結果]
```

### 語意描述軌

圖片先轉成文字描述，再由 Qwen3 Embedding 轉成語意向量。這條路徑較能理解完整情境、人物動作及抽象描述。

- Flickr8k：可直接使用資料集提供的 captions，快速驗證完整流程。
- 自有照片：使用 Qwen2.5-VL 自動產生繁體中文描述。
- 向量儲存：獨立寫入 Semantic ChromaDB collection。

### CLIP 跨模態軌

圖片由原始 CLIP image encoder 建立向量，中文或英文查詢由 multilingual CLIP text encoder 建立相同 512 維空間的查詢向量。

這條路徑可直接比對圖片視覺特徵，不依賴 VLM 生成的文字，因此也能降低描述錯誤或幻覺造成的影響。

### RRF 排名融合

兩條路徑的模型、維度與距離分布不同，因此不直接相加 cosine similarity，而是使用 Reciprocal Rank Fusion：

```text
RRF(document) = Σ weight_track / (k + rank_track)
```

排名融合可以保留兩個模型各自的強項，也避免將 1024／2560 維文字向量與 512 維 CLIP 向量硬塞進同一個 collection。

## 可行性調整

相較於簡報中的概念架構，Notebook 做了以下工程調整：

- 將不同維度的向量拆成兩個 ChromaDB collections。
- 正確區分 CLIP 圖片編碼器與 multilingual CLIP 文字編碼器。
- 預設使用較輕量的 Qwen3-Embedding-0.6B；硬體足夠時可改回 4B。
- 預設只在缺少現成 caption 時才延遲載入 Qwen2.5-VL。
- 初次執行限制為 500 張，確認流程後才建立完整 Flickr8k 索引。
- 支援增量建庫，重新執行時會跳過兩軌都已存在的圖片。
- Gradio 預設只開本機網址，不主動建立公開分享連結。

## 專案結構

```text
基於 VLM 與雙軌向量檢索之無標籤照片語意搜尋系統/
├─ clip_embedding.ipynb
├─ clip_embedding_original_backup.ipynb
├─ 人工智慧實務期末報告.pptx
├─ flickr8k/
│  └─ versions/1/
│     ├─ Images/
│     └─ captions.txt
└─ photo_db_dual_track/          # 首次建庫後自動產生
```

## 執行需求

- Python 3.10 以上
- Jupyter Notebook 或 JupyterLab
- 建議使用 NVIDIA GPU；只有 CPU 也可執行，但建立向量與 VLM 描述會較慢
- 首次執行需要網路下載模型
- 完整模型及向量資料庫需要數 GB 磁碟空間

Notebook 的第一個程式碼 cell 已包含必要套件：

```python
%pip install -U "sentence-transformers>=3.4" "chromadb>=1.0" \
    "gradio>=5.0" "transformers>=4.51" accelerate pillow-heif tqdm
```

安裝完成後如果 Jupyter 要求重新啟動 kernel，請先重新啟動，再由設定 cell 開始依序執行。

## 快速開始

1. 使用 Jupyter 開啟 `clip_embedding.ipynb`。
2. 執行套件安裝 cell。
3. 保留預設設定：

   ```python
   CAPTION_MODE = "auto"
   MAX_ITEMS = 500
   REBUILD = False
   ```

4. 由上到下執行所有 cells。
5. 等待兩個 collection 建立完成。
6. 在 Gradio 輸入查詢文字並查看搜尋結果與雙軌明細。

第一次驗證不會載入 Qwen2.5-VL，因為 Flickr8k 已有 captions。這能先確認資料讀取、兩軌向量、ChromaDB、RRF 與 Gradio 都能正常串接。

## 重要設定

| 參數 | 預設值 | 用途 |
|---|---:|---|
| `CAPTION_MODE` | `"auto"` | 優先使用 Flickr captions，缺少時才使用 Qwen2.5-VL |
| `MAX_ITEMS` | `500` | 限制本次處理張數；完整建庫改成 `None` |
| `BATCH_SIZE` | `32` | 圖片與文字向量的批次大小 |
| `REBUILD` | `False` | 是否強制重算所選圖片 |
| `DEVICE` | 自動判斷 | 有 CUDA 時使用 GPU，否則使用 CPU |
| `SEMANTIC_MODEL` | Qwen3-Embedding-0.6B | 語意描述與查詢向量模型 |
| `VLM_MODEL` | Qwen2.5-VL-3B-Instruct | 自有照片的自動描述模型 |

### 模型切換

Notebook 預設採用較容易執行的模型：

```python
SEMANTIC_MODEL = "Qwen/Qwen3-Embedding-0.6B"
VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
```

如果 GPU 記憶體足夠，可切換成簡報規劃的模型：

```python
SEMANTIC_MODEL = "Qwen/Qwen3-Embedding-4B"
VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
```

更換模型後會使用不同名稱或維度的 ChromaDB collection，避免舊向量與新向量發生維度衝突。

## 使用 Flickr8k

專案會自動尋找以下路徑：

```text
flickr8k/versions/1/Images/
flickr8k/versions/1/captions.txt
```

保留 `CAPTION_MODE="auto"` 即可。系統會把每張圖片最多五句 caption 合併成較完整的描述，再建立語意描述軌向量。

完成 500 張測試後，可改成：

```python
MAX_ITEMS = None
```

再次執行建庫 cell，即可處理完整資料集。已同時存在於兩個 collection 的圖片會被略過。

## 使用自己的照片

1. 在專案根目錄建立 `dataset/` 或 `images/`。
2. 將 JPG、JPEG、PNG、WEBP、HEIC 或 HEIF 照片放入資料夾。
3. 暫時移開 Flickr8k，或在 Notebook 中把 `IMAGE_DIR` 指向自有照片資料夾。
4. 修改設定：

   ```python
   CAPTION_MODE = "qwen"
   MAX_ITEMS = 20
   ```

5. 先用 20–50 張測試 VLM 的速度與 GPU 記憶體，再逐步增加數量。

VLM prompt 已限制模型只描述照片中可見的事實，並要求不推測人物姓名、關係、職業或事件，以減少幻覺與語意偏移。

## Gradio 介面

介面提供：

- 自然語言查詢
- Top-K 結果數調整
- 語意描述軌權重
- CLIP 軌權重
- 圖片結果 Gallery
- RRF 分數、各軌排名、各軌 cosine similarity 與圖片描述明細

預設啟動方式：

```python
demo.launch(share=False, inline=True, show_error=True)
```

`share=False` 只提供本機網址。確定需要讓其他人連線時，才改成 `share=True`；公開網址可能讓持有連結的人存取介面。

## 向量資料庫

首次建立後會產生：

```text
photo_db_dual_track/
```

內含兩類 collection：

- `semantic_caption_<dimension>`：儲存圖片描述的 Qwen3 向量
- `visual_clip_512`：儲存 CLIP 圖片向量

兩個 collection 使用相同圖片 ID，因此融合後可以回到同一個檔案與 metadata。

若只想加入新照片，保留：

```python
REBUILD = False
```

若更換 caption、模型或需要重新計算所選圖片，可暫時設定：

```python
REBUILD = True
```

## 常見問題

### 找不到圖片資料夾

確認 Notebook 是從專案資料夾啟動，並確認至少存在下列其中一個位置：

```text
flickr8k/versions/1/Images/
dataset/
images/
```

### CUDA out of memory

依序嘗試：

1. 降低 `BATCH_SIZE`，例如從 32 改為 8。
2. 降低 `MAX_ITEMS`。
3. 使用預設的 0.6B／3B 模型。
4. 關閉其他占用 GPU 的程式並重新啟動 kernel。
5. 將 `DEVICE` 改為 `"cpu"`，但執行時間會增加。

### 第一次執行很久

第一次需要下載並載入 CLIP、multilingual CLIP 與 Qwen3 Embedding。只有在需要自動描述照片時才會另外載入 Qwen2.5-VL。

### ChromaDB 顯示維度不一致

不要將不同模型產生的向量寫進同一個 collection。本版會依用途與維度建立不同 collection；若曾手動改過 collection 名稱，請恢復 Notebook 預設命名或建立新的資料庫目錄。

### 中文查詢結果不理想

確認查詢使用的是 `clip-ViT-B-32-multilingual-v1` 文字編碼器，而不是原始英文 CLIP text encoder。也可以提高語意描述軌權重，讓完整文字描述主導排名。

### 自有照片描述出現不存在的內容

可縮短 VLM 的 `max_new_tokens`、強化 `CAPTION_PROMPT` 的可見事實限制，或人工抽查 captions。雙軌設計仍會保留 CLIP 直接視覺檢索結果，降低單一路徑錯誤的影響。

## 驗證範圍

目前 Notebook 已完成：

- Jupyter Notebook JSON 格式驗證
- 全部 Python cells 語法編譯檢查
- Flickr8k 資料夾與 captions 路徑對應
- 雙 collection 維度隔離設計
- RRF 融合與 Gradio 輸出流程

完整模型推論仍需在實際執行環境下載模型後驗證。建議先以 500 張 Flickr8k 圖片完成端到端測試，再建立完整索引。

## 參考資源

- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [Multilingual CLIP](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)
- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Gradio Documentation](https://www.gradio.app/docs)

## 備份

原始 Notebook 已保留為：

```text
clip_embedding_original_backup.ipynb
```

如需比較修改前後的架構，可保留此檔；正式執行請使用 `clip_embedding.ipynb`。
