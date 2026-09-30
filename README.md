# 有色金属领域实体关系抽取 — 实验二

本文件夹是**实验二**上课专用内容，从关系样本标注开始，不含爬虫。

## 目录说明

```text
实验二/
├── 实验手册.md              # 原理 + 步骤 + 结果表
├── README.md
├── requirements.txt
├── config/config.yaml
├── data/
│   ├── dicts/               # 产品 / 机构 / 矿产 / 地名词典（与实验一同步）
│   ├── raw/corpus.txt       # 与实验一同步的完整语料（约 19 万句）
│   ├── processed/           # 全量关系样本 train/test.jsonl
│   └── embeddings/          # Word2Vec（运行后生成）
├── scripts/
│   ├── 01_build_dataset.py
│   ├── 02_train_embeddings.py
│   ├── 03_train.py
│   └── 04_predict.py          # 输入句子，输出关系
├── src/
└── outputs/
```

## 快速开始

```bash
cd 实验二
pip install -r requirements.txt
python scripts/01_build_dataset.py
python scripts/02_train_embeddings.py
python scripts/03_train.py
python scripts/04_predict.py --text "云南铝业股份有限公司拥有云南涌鑫金属加工有限公司三个控股子公司"
```

详细说明见 **`实验手册.md`**。
