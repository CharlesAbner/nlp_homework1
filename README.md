# 基于 BERT 的中文新闻分类实验

本项目基于 `bert-base-chinese` 预训练模型完成中文新闻标题分类实验。数据集采用今日头条新闻分类数据，模型在预训练 BERT 的基础上添加序列分类层，并在下游分类数据上进行微调。

## 项目结构

```text
.
├── data/
│   ├── train.csv
│   ├── valid.csv
│   ├── test.csv
│   └── label_map.csv
├── outputs/
├── src/
│   ├── prepare_toutiao.py
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## 环境准备

```bash
conda activate bert_chinese
pip install -r requirements.txt
```

## 数据格式

`data/train.csv` 需要包含两列：

```csv
text,label
对于联想把5G的票投给高通，华为微弱劣势丢失了标准，你怎么看？,news_tech
溧阳金坛多处房产白菜价拍卖！,news_house
```

如果没有 `data/valid.csv`，训练脚本会自动从 `train.csv` 中切出一部分作为验证集。

## 今日头条数据预处理

原始文件 `data/toutiao_cat_data.txt` 的格式是：

```text
新闻ID_!_数字标签_!_英文类别_!_新闻标题_!_关键词
```

生成训练、验证、测试集：

```bash
python src/prepare_toutiao.py --samples-per-label 1000
```

运行后会生成：

```text
data/train.csv
data/valid.csv
data/test.csv
data/label_map.csv
```

如果想使用全量 382688 条数据：

```bash
python src/prepare_toutiao.py --samples-per-label 0
```

## 训练

```bash
python src/train.py
```

可选参数：

```bash
python src/train.py --epochs 3 --batch-size 8 --max-length 64
```

训练完成后，模型会保存到：

```text
outputs/bert_text_cls/
```

## 预测

```bash
python src/predict.py "苹果发布新一代芯片性能大幅提升"
```

输出示例：

```text
text: 苹果发布新一代芯片性能大幅提升
label: news_tech
confidence: 0.7352
```

## 实验设置

- 预训练模型：`bert-base-chinese`
- 最大序列长度：64
- 优化器：AdamW
- 学习率：2e-5
- 评价指标：accuracy、macro-F1
