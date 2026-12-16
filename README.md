# SECOM 半导体制造良率预测

深度学习课程设计项目：基于 UCI SECOM 数据集的晶圆良率/失效预测。项目比较逻辑回归、随机森林、XGBoost、MLP 和 1D-CNN，并包含特征选择、类别不平衡处理、时间外推验证、阈值选择与 SHAP 特征归因实验。

## 研究问题

在半导体制造中，每一片晶圆会经过大量在线传感器测量。若能在最终测试前识别出高风险晶圆，就有机会减少报废和返工。本项目研究：

> 仅使用匿名化的在线传感器数据，能否以可用的精确率提前识别失效晶圆？在样本仅 1567 片、失效样本 104 片（6.64%）的条件下，不同模型和类别不平衡策略分别带来多少收益？

## 数据

- 数据集：SECOM（UCI Machine Learning Repository）
- 规模：1567 片晶圆 × 590 个传感器特征，104 个失效样本
- 来源：McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C54305>
- 获取方式：

```bash
python data/download_data.py
```

下载后的 `secom.data` 和 `secom_labels.data` 位于 `data/raw/`。数据文件体积较大，Git 仓库默认不提交原始数据，只保留下载脚本。

## 目录结构

```text
ic-yield-ai/
├─ data/
│  ├─ download_data.py       # 下载并解压 SECOM
│  └─ raw/                   # 运行下载脚本后生成
├─ src/
│  ├─ data.py                # 数据读取与描述统计
│  ├─ models.py              # 预处理、五种模型与 PyTorch 封装
│  └─ evaluation.py          # 指标、重复分层交叉验证、阈值选择
├─ scripts/
│  ├─ run_cv.py              # 主实验：5×5 重复分层交叉验证
│  ├─ run_ablation.py        # 特征选择/类别权重/SMOTE/缺失指示变量消融
│  ├─ run_temporal.py        # 时间外推验证与操作阈值分析
│  └─ run_interpret.py       # SHAP 与置换重要性
├─ results/                  # 实验输出（CSV/PNG/NPZ）
├─ report/                   # 课程设计报告（DOCX/PDF）
└─ requirements.txt
```

## 环境

- Python 3.12
- Windows 11，AMD Ryzen 7 6800H，16 GB RAM，CPU 训练
- 主要依赖版本见 `requirements.txt`

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 运行

```bash
# 1. 下载数据（只需一次）
python data/download_data.py

# 2. 主实验：5 个模型 × 5 次重复 × 5 折
python scripts/run_cv.py

# 3. 消融实验
python scripts/run_ablation.py

# 4. 时间外推与阈值分析
python scripts/run_temporal.py

# 5. SHAP / 置换重要性
python scripts/run_interpret.py

# 6. 生成报告插图
python scripts/make_figures.py
```

## 防止信息泄漏的做法

- 缺失值填补、Robust 标准化、F 检验特征选择均放在 `Pipeline` 中，只在训练折上拟合。
- 报告的主表使用 5×5 重复分层交叉验证；每一折重新拟合预处理与模型。
- 额外使用按时间排序的前 80%/后 20% 划分做外推验证。
- 操作阈值只在内层 3 折交叉验证的训练部分选择，再用于未来的测试块。
- SHAP 和置换重要性在同一时间外推的留出测试集上计算。

## 课程设计报告

- `report/ic-yield-ai-report.docx`：可编辑的 Word 报告
- `report/ic-yield-ai-report.pdf`：5 页 PDF（4 幅图、4 张表）
- 报告首页已写入 GitHub 链接 `https://github.com/321zy123/ic-yield-ai`；学号、姓名仍留空，提交前请填写，并另存为 `学号-姓名.pdf`
- 代码仓库已上传至 `https://github.com/321zy123/ic-yield-ai`（main 分支，public）
- 重新生成报告：

```bash
python scripts/build_report.py --student-id 你的学号 --student-name 你的姓名 --github https://github.com/321zy123/ic-yield-ai
```

提交要求：PDF 发送至 `3220496854@qq.com`，截止 2026 年 12 月 20 日；重复提交以最后版本为准。

## 复现结果

运行 `scripts/run_cv.py` 后将打印并保存：

- `results/cv_summary.csv`：各模型 AP、ROC-AUC、前 10% 报警预算下的精确率/召回率
- `results/cv_fold_metrics.csv`：25 个外层折的逐折指标
- `results/cv_predictions.csv`：逐折预测概率，用于 PR 曲线

其余脚本分别生成 `ablation.csv`、`temporal_metrics.csv`、`temporal_predictions.csv`、`shap_importance.csv` 和 `permutation_importance.csv`。

## 引用

```bibtex
@misc{DBLP:data/10/McCannJ08,
  author       = {Michael McCann and Adrian Johnston},
  title        = {{SECOM}},
  publisher    = {{UCI-MLR}},
  year         = {2008},
  month        = nov,
  howpublished = {\url{https://doi.org/10.24432/C54305}}
}
```
