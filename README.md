# video-feedback-miner

视频评论与弹幕的情感分析与主题挖掘

输入 B站 / 腾讯视频的评论与弹幕，一条命令产出：情感标注与仲裁、BERT/LSTM 准确率对比、BERT 情感分类结果、正负情感关键词、LDA 正负主题与 pyLDAvis 交互图、弹幕集中爆发窗口、跨平台主题重合率，以及一份内嵌全部图表的 HTML 报告。

---

## 功能与实现对照

| 功能 | 实现位置 | 说明 |
|---|---|---|
| B站 / 腾讯视频评论与弹幕采集 | `src/vfm/crawler.py` | B站 WBI 签名搜索、评论分页（断点续爬）、弹幕 XML；腾讯评论/弹幕接口（需配置 vid） |
| 垃圾评论过滤 `len(set(s))/len(s) > 0.5` | `preprocess.is_informative` | 空文本、重复字符文本过滤统计 |
| jieba 分词 + 自定义词库 + 停用词 | `preprocess.ChineseTokenizer` | 内置停用词、B站梗/角色名自定义词典（可配置） |
| 时间戳秒 → `HH:MM:SS` | `preprocess.time_sec_to_hms` | 弹幕 `time_str` |
| SnowNLP 情感打分 | `labeling.snownlp_score` | 概率越接近 1 越积极，按阈值分 0/1/2 |
| 百度 AI 开放平台情感标注 | `labeling.BaiduSentimentClient` | 有密钥时走真实 API；无密钥用本地情感词典兜底 |
| 两个标注器分歧 → 人工标注 | `labeling.adjudicate` / `annotate_cli` / `export_annotation_queue` / `apply_manual_annotations` | 默认启发式仲裁（SnowNLP 分数 + 第二标注器置信度 + 词典），并导出 `annotation_queue.csv` 供人工复核回填 |
| BERT / LSTM 对比，取准确率高者 | `train.run_training_suite`、`models.py` | 评论/弹幕分别训练 BERT 与 LSTM，输出准确率对比，自动选用最优模型 |
| BERT 情感分类输出 0/1/2 | `train.train_bert`、`Predictor` | 预训练中文小模型微调（`uer/chinese_roberta_L-2_H-128`，镜像 `hf-mirror.com`）；离线回退本地小型 BERT |
| 正负关键词提取（表 2、表 3） | `keywords.py` | TF-IDF / TextRank，按情感分组，输出宽表与权重表 + 词云 |
| LDA：`max_df=0.99, min_df=0.002`，K=3，每主题 30 词 | `topics.fit_lda` | `CountVectorizer` + `LatentDirichletAllocation` |
| K 选择（困惑度 / 一致性） | `topics.select_k` | 遍历 K 候选，计算困惑度与 gensim c_v 一致性 |
| pyLDAvis 交互可视化 | `topics.save_pyldavis` | 直接传入 sklearn LDA 矩阵（兼容 pyLDAvis 3.x） |
| 跨平台主题对比（重合率约 70%） | `topics.keyword_overlap`、`pipeline.stage_analyze` | B站 vs 腾讯正负主题关键词重合率 / Jaccard |
| 弹幕 1 分钟粒度、密度曲线（图 6） | `burst.minute_counts`、`burst.density_curve` | 核密度估计 |
| 各时段弹幕数量（图 7） | `burst.hourly_counts` | 0~23 时柱状图 |
| 弹幕集中爆发处理（表 6） | `burst.detect_burst_windows`、`burst.burst_window_analysis` | 分钟计数平滑 + `find_peaks`，输出窗口关键词、LDA 主题词、情感占比 |
| 集中处弹幕情感分析（图 8） | `burst.burst_window_analysis` + `visualize.plot_sentiment_*` | 每个窗口逐条弹幕情感极性折线 |
| 可视化与结论 | `visualize.py`、`report.py` | 全部图 PNG、报告 `report.html` / `report.md` |

---

## 目录结构

```
video-feedback-miner/
├── config.yaml              # 全局配置（路径、模型、LDA、弹幕爆发参数等）
├── pyproject.toml / requirements.txt
├── src/vfm/
│   ├── config.py            # 配置加载（默认值 + yaml 深合并）
│   ├── demo_data.py         # 离线演示数据生成（《大鱼海棠》风格，三峰弹幕时间分布）
│   ├── crawler.py           # B站 / 腾讯视频真实抓取
│   ├── preprocess.py        # 清洗、垃圾过滤、jieba 分词、停用词
│   ├── labeling.py          # SnowNLP、百度 API/词典、仲裁、人工队列
│   ├── dataset.py           # 词表、Dataset、分层划分
│   ├── models.py            # BiLSTM(注意力池化)、BERT 封装
│   ├── train.py             # 训练/评估/模型对比/全量预测/模型存取
│   ├── keywords.py          # 关键词提取与词频
│   ├── topics.py            # LDA、K 选择、pyLDAvis、重合率
│   ├── burst.py             # 弹幕时间分析
│   ├── visualize.py         # 全部图表
│   ├── report.py            # HTML/Markdown 报告构建
│   ├── pipeline.py          # 各阶段编排 + 报告内容
│   └── cli.py / __main__.py # 命令行入口
├── tests/                   # pytest 测试（含端到端冒烟）
├── data/                    # 运行时生成：demo/ raw/ processed/
└── outputs/                 # 运行时生成：figures/ tables/ metrics/ models/ reports/
```

## 安装

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -e . --no-deps
```

Python 3.10+。Windows 下图表中文依赖 `Microsoft YaHei` / `SimHei` 字体（系统自带）。
BERT 默认从 `https://hf-mirror.com` 下载 `uer/chinese_roberta_L-2_H-128`（约 3.2M 参数，CPU 可训练）；
无网络时设置 `models.bert.pretrained: false` 会回退到本地小型 BERT 配置（同架构、字符级分词）。

## 快速开始

```bash
python -m vfm run-all --source demo
```

依次执行：生成演示数据 → 预处理 → 双标注器标注 → BERT/LSTM 训练对比 → 关键词/LDA/弹幕爆发分析 → 生成报告。

分步执行：

```bash
python -m vfm demo                       # 1. 生成 data/demo/*.csv
python -m vfm preprocess --source demo   # 2. 清洗+分词 → data/processed/*_clean.csv
python -m vfm label                      # 3. 双标注+仲裁 → labeled.csv + annotation_queue.csv
python -m vfm train                      # 4. BERT vs LSTM → outputs/models, table1
python -m vfm analyze                    # 5. 关键词/LDA/pyLDAvis/弹幕爆发/全部图表
python -m vfm report                     # 6. outputs/reports/report.html + report.md
```

## 真实数据抓取

```bash
# B站：按关键词搜索（默认“大鱼海棠”）抓前 N 个视频的评论与弹幕
python -m vfm crawl --source bilibili --max-videos 3
# 或直接指定 BV 号
python -m vfm crawl --source bilibili --bvid BV1VvVwz5EcT

# 用真实数据重跑全流程（读取 data/raw/{platform}_*.csv）
python -m vfm run-all --source bilibili
```

- 抓取特性：请求限速、失败重试、每页增量落盘、按视频缓存在 `data/raw/_parts/`（重跑自动跳过已完成部分）。
- B站评论接口 `x/v2/reply` 会返回一级评论；弹幕来自 `comment.bilibili.com/{cid}.xml`，其中的 `ctime` 同时给出了弹幕发送小时，可直接用于图 7 的时段分布。
- **B站评论未登录限制**：未携带登录 Cookie 时，评论接口实测每个视频仅返回前 3 条一级评论（弹幕接口不受影响，可完整下载）。需要完整评论时，请在 `config.yaml` 的 `crawler.bilibili.cookie` 或环境变量 `BILI_COOKIE` 中填入含 `SESSDATA` 的浏览器 Cookie，并适当调大 `crawler.max_comment_pages`。
- 腾讯视频：在 `config.yaml` 的 `crawler.tencent` 填入 `vid` / `comment_id`（用 Fiddler 抓包获得）后执行 `python -m vfm crawl --source tencent`。平台接口可能变动，代码内置了字段兼容与明确报错；若接口不可用，日志会给出原因，不影响 B站数据链路。

## 输出物

`outputs/`（每次运行都会根据 `config.yaml` 的 `paths.output_dir` 落盘，可通过 `outputs/metrics/run_summary.json` 查看本次摘要）：

| 路径 | 内容 |
|---|---|
| `figures/fig1_pipeline.png` | 图 1 整体技术思路 |
| `figures/fig2_lda_structure.png` | 图 2 LDA 三层贝叶斯模型结构 |
| `figures/fig3_sentiment_pie.png` | 图 3 BERT 情感分类占比 |
| `figures/ldavis_{platform}_{comment|danmaku}_{pos|neg}.html` | pyLDAvis 交互式主题可视化 |
| `figures/topics_*.png` | 各语料桶主题 Top 词条形图 |
| `figures/wordcloud_*.png` | 正负情感词云 |
| `figures/fig6_danmaku_density.png` | 图 6 弹幕密度曲线 |
| `figures/fig7_hourly_bar.png` | 图 7 各时段弹幕数量 |
| `figures/fig8_burst_*.png` | 图 8 爆发窗口情感折线（单窗口 + 拼图） |
| `tables/table1_model_comparison.csv` | 表 1 BERT / LSTM 准确率对比 |
| `tables/table2_comment_keywords.csv` / `table3_danmaku_keywords.csv` | 表 2 / 表 3 评论、弹幕正负关键词 |
| `tables/table4_topics_bilibili.csv` / `table5_topics_tencent.csv` | 表 4 / 表 5 正负文本主题 |
| `tables/table6_burst_keywords.csv` | 表 6 弹幕集中处关键词与主题词 |
| `tables/k_selection.csv` / `platform_overlap.csv` | K 值评估表 / 跨平台主题词重合率 |
| `tables/annotation_queue.csv` | 分歧样本人工标注队列（`human_label` 列留空） |
| `metrics/*.json` | 各阶段统计、模型评估明细、爆发窗口、运行摘要 |
| `models/{bert,lstm}_{comment,danmaku}/` | 训练好的模型、词表/分词器与元数据 |
| `reports/report.html` / `report.md` | 汇总报告（HTML 内嵌 base64 图片，单文件可离线打开） |

## 数据格式

原始 CSV（`data/demo/` 或 `data/raw/`，文件名 `{platform}_{comments|danmaku}.csv`）：

| 列 | 说明 |
|---|---|
| `platform` | `bilibili` / `tencent` |
| `type` | `comment` / `danmaku` |
| `text` | 原始文本 |
| `time_sec` | 弹幕出现时间（秒；评论为空） |
| `time_str` | 弹幕 `HH:MM:SS`；评论为发帖时间 |
| `hour` | 发帖/发送小时（0~23），用于图 7 |
| `like_count` | 点赞数 |
| `video_id` / `user` | 来源视频、用户 |
| `gt_label` | **仅演示数据有**：生成时的真实情感（0/1/2，-1 为垃圾噪声），流水线不使用，仅用于标注质量诊断 |

## 配置说明（config.yaml 摘要）

- `crawler`：数据源、关键词、抓取数量上限、限速、腾讯 vid。
- `preprocess.min_unique_ratio`：垃圾过滤阈值（0.5）。
- `sentiment`：SnowNLP 正/负阈值（0.6/0.4）、百度密钥（也可用环境变量 `BAIDU_AI_API_KEY` / `BAIDU_AI_SECRET_KEY`）、仲裁模式 `heuristic|manual`。
- `models.bert`：模型名、镜像、`pretrained`、`max_len`、`epochs`、`batch_size`、`max_samples`；`models.lstm`：词向量/隐藏维度、层数、epochs。
- `lda`：`n_topics`（默认 3）、`k_mode`（`fixed` 固定 K / `auto` 按一致性取优）、`max_df`、`min_df`、`n_top_words`、`compute_k_selection`。
- `burst`：`window_minutes`（窗口半径）、`top_k`（爆发窗口数）、`min_gap_minutes`、情感折线最大点数。

## 测试

```bash
python -m pytest
```

覆盖：配置合并、预处理与垃圾规则、标注/仲裁/人工回填、演示数据分布、词表/模型前向、LSTM/BERT 训练与保存加载、关键词、LDA/K 选择/pyLDAvis、弹幕爆发、图表与报告，以及一个完整端到端冒烟测试（小样本 + 本地小型 BERT）。

## 方法说明与局限

- **演示数据 vs 真实数据**：`--source demo` 的数据由模板生成，仅用于验证方法链路与离线复现；用于汇报或写作的结论应对真实抓取数据运行。
- **弱标注**：SnowNLP、本地词典与百度 API 均非金标；`annotation_queue.csv` 给出分歧样本供人工复核，`label --annotate` 可在终端逐条标注回填。
- **小模型**：受 CPU 条件限制，默认 BERT 为 2 层 128 维中文预训练模型；如需更高精度可改 `models.bert.name`（如 `bert-base-chinese`）并延长训练。
- **pyLDAvis HTML** 引用 CDN 上的 d3/ldavis 脚本与样式，离线环境打开时需联网；同目录下 `topics_*.png` 为静态替代。
- **腾讯接口**可能随平台调整，需要按实际抓包结果核对参数；默认全流程演示与 B站抓取链路不依赖腾讯接口。
