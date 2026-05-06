# 天池新闻推荐：融合召回信息与语义ID的 Transformer 排序实验

本仓库整理了一个面向天池新闻推荐任务的离线推荐实验框架，重点实现了：

- 无 `testA` 泄露的 last-click 离线评估；
- 官方 ItemCF baseline；
- 多路召回与候选合并；
- 融合文章 embedding 与召回画像的 Semantic ID 构建；
- 基于 TransformerEncoder 的候选重排序；
- RQ-VAE / Residual KMeans 等多种语义码本实验。

> 说明：仓库只发布代码与项目说明，不包含比赛原始数据、embedding 文件、预测结果、缓存文件或模型权重。

## 1. 项目背景

任务目标是在新闻推荐场景下，根据用户历史点击行为，为每个用户预测下一篇最可能点击的文章。

本项目采用统一离线评估方式：

```text
train_click_log.csv 内部按用户切分
-> 每个验证用户最后一次点击作为 label
-> label 之前的点击作为用户历史
-> 计算 HitRate@5/10、Recall@5/10、MRR@5/10
```

`testA_click_log.csv` 不参与任何离线训练、调参、召回构建、排序训练或指标计算。

## 2. 数据文件

运行前需要自行准备以下比赛数据，并放在项目根目录：

```text
train_click_log.csv
testA_click_log.csv
articles.csv
articles_emb.csv
```

这些文件已被 `.gitignore` 忽略，不会上传到 GitHub。

## 3. 目录结构

```text
analysis/
  baseline/          # 官方 ItemCF baseline 离线复现
  best/              # 多路召回、候选合并、传统排序模块
  generative/        # Semantic ID、RQ-VAE、Transformer ranker
  config.py          # 统一参数配置
  data.py            # 数据读取与 last-click 切分
  metrics.py         # HitRate / Recall / MRR 指标
  run.py             # 统一运行入口
  report.py          # 报告生成
```

## 4. 最优生成式增强方案

当前主实验分支为：

```text
grid-rqvae-32x4-rw15-txlarge
```

最后一次调参版本使用：

```text
Semantic ID: (32,32,32,32)+dedup
recall_weight: 1.5
max_seq_items: 16
n_heads: 8
n_layers: 3
d_model: 128
```

不过从离线指标看，最终推荐作为项目主线的最优生成式增强方案是：

```text
Residual KMeans Semantic ID (128,128,256)+dedup
+ recall-aware article profile
+ TransformerEncoder candidate ranker
```

整体流程：

```mermaid
flowchart LR
    A["train_click_log.csv"] --> B["last-click 离线切分"]
    B --> C["用户历史"]
    B --> D["验证 label"]
    E["多路召回结果"] --> F["merged_candidates.csv"]
    F --> G["召回画像聚合"]
    H["articles_emb.csv"] --> I["文章 embedding"]
    I --> J["L2 normalize + PCA whitening"]
    G --> K["召回画像特征"]
    J --> L["特征融合"]
    K --> L
    L --> M["Semantic ID 码本"]
    M --> N["dedup token"]
    C --> O["历史 SID 序列"]
    O --> P["TransformerEncoder"]
    N --> Q["候选文章 SID"]
    F --> Q
    P --> R["候选点击概率"]
    Q --> R
    R --> S["TopK 排序评估"]
```

## 5. 指标结果

离线验证集规模：

```text
valid_users = 30,000
candidate_rows = 4,575,600
candidate_items_per_user_mean = 152.52
```

### 5.1 Baseline 对比

| 方法 | HitRate@5 / Recall@5 | MRR@5 | HitRate@10 / Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| 官方 ItemCF baseline | 0.2579 | 0.1492 | 0.3701 | 0.1641 |
| 最优 Semantic ID + Transformer ranker | 0.3463 | 0.2129 | 0.4443 | 0.2260 |

相对官方 baseline：

```text
MRR@10: 0.1641 -> 0.2260，相对提升约 37.7%
HitRate@10 / Recall@10: 0.3701 -> 0.4443，相对提升约 20.1%
```

### 5.2 码本实验对比

| 语义ID方案 | codebook | semantic_code_count | collision_rate | max_collision_size | HitRate@10 / Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| Residual KMeans GRID 最优方案 | `(128,128,256)+dedup` | 7,533 | 0.7033 | 93 | 0.4443 | 0.2260 |
| RQ-VAE | `(32,32,32,32)+dedup` | 23,198 | 0.1899 | 55 | 0.4307 | 0.2232 |
| RQ-VAE | `(128,128,128)+dedup` | 22,611 | 0.2219 | 25 | 0.4246 | 0.2230 |
| RQ-VAE + 大 Transformer | `(32,32,32,32)+dedup` | 22,191 | 0.1816 | 103 | 0.4309 | 0.2229 |

## 6. 运行方式

建议使用 E 盘 Conda 环境中的 `torch_gpu`：

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' -m analysis.run --mode debug --routes baseline
```

运行官方 ItemCF baseline：

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' -m analysis.run --mode full --routes baseline
```

运行生成式增强 / GRID-style ranker：

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' -m analysis.run --mode full --routes grid
```

完整三路线运行：

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' -m analysis.run --mode full --routes baseline,best,generative
```

## 7. 输出文件

运行结果默认写入：

```text
analysis/outputs/
```

主要报告：

```text
analysis/outputs/reports/offline_comparison_report.md
analysis/outputs/reports/semantic_id_transformer_summary.md
```

`analysis/outputs/` 已被 `.gitignore` 忽略，不会上传到 GitHub。

## 8. 项目亮点

- 构建了无测试集泄露的离线评估框架；
- 对比了官方 ItemCF baseline、多路召回、传统排序、Semantic ID + Transformer 排序；
- 将文章 embedding 与多路召回画像融合，用于构建层级语义ID；
- 通过 dedup token 解决语义码本冲突；
- 探索了 Residual KMeans 与 RQ-VAE 两类码本构建方式；
- 最优方案在离线验证上达到 `MRR@10=0.2260`，相比官方 ItemCF baseline 提升约 `37.7%`。

## 9. 注意事项

本仓库不包含原始比赛数据和大规模中间产物。若需要复现实验，请先将比赛数据放入项目根目录，并确保 `analysis/outputs/best/merged_candidates.csv` 等候选池文件已由对应路线生成。
