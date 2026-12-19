# Python Plot Project（已停用）

**這個 repo 已經停用，不再更新。所有內容已搬到 [bcjohnblue/blog](https://github.com/bcjohnblue/blog) 的 [`plots/`](https://github.com/bcjohnblue/blog/tree/main/plots) 資料夾。**

## 為什麼搬走

這裡的程式是用來畫 [bcjohn's blog](https://blog.bcjohn.com) 文章中的圖片。原本文章和畫圖程式分在兩個 repo，改一張圖要在兩邊各改一次，再手動把圖複製過去。合併之後，文章、圖片和畫圖程式可以在同一個 repo、同一個 PR 裡一起修改。

## 搬到哪裡

目錄結構沒有變，只是整個放進 `plots/` 底下，commit 歷史也一併保留：

| 這個 repo 的路徑 | 新的位置 |
| :-- | :-- |
| `2025/07/gradient/adam-bgd.py` | [`blog/plots/2025/07/gradient/adam-bgd.py`](https://github.com/bcjohnblue/blog/blob/main/plots/2025/07/gradient/adam-bgd.py) |
| `<年>/<月>/<主題>/<檔名>.py` | `blog/plots/<年>/<月>/<主題>/<檔名>.py` |

也就是把網址中的 `python-plot/blob/main/` 換成 `blog/blob/main/plots/`。

安裝與執行方式請看新位置的 [plots/README.md](https://github.com/bcjohnblue/blog/blob/main/plots/README.md)。
