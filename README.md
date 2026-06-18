# 四川大学匹兹堡学院 (SCUPI) CS1675: Intro to Machine Learning (Fall 2026)

CS1675 课程资料与学生代码仓库。

## 目录结构

```
.
├── lec/          # 课程讲义与 Jupyter Notebook 演示
│   ├── lec02/    # Python / NumPy 基础
│   ├── lec03/    # Pandas 数据处理
│   ├── lec04/    # 数据可视化 (Matplotlib)
│   ├── lec05/    # 数据可视化 (Plotly)
│   ├── lec06/    # 线性回归
│   ├── lec07/    # 梯度下降
│   ├── lec08/    # 分类与逻辑回归
│   ├── lec11/    # 决策树
│   ├── lec12/    # 集成学习
│   ├── lec13/    # 支持向量机 (SVM)
│   ├── lec14/    # 无监督学习 / 聚类
│   ├── lec15/    # 主成分分析 (PCA)
│   ├── lec16/    # 神经网络 I
│   ├── lec18/    # 卷积神经网络 (CNN)
│   ├── lec19/    # 神经网络 II
│   ├── lec21/    # RNN / Transformers
│   ├── lec22/    # 自监督学习
│   └── lec24/    # 强化学习
├── hw/           # 作业
│   ├── hw0_demo/ # HW0：环境配置与提交流程演练
│   ├── hw1/      # HW1：图像变换与线性分类
│   ├── hw2/      # HW2：Kaggle 竞技场 (LMArena)
│   ├── hw3/      # HW3：反向传播与优化器
│   ├── hw4/      # HW4：DNA/音频分类 + 论文阅读
│   └── hw5/      # HW5：LLM 微调
└── disc/         # 讨论课材料
    └── disc1/    # 数学基础回顾
```

## 环境配置

### 1. 克隆仓库

```bash
git clone <你的仓库地址>
cd CS1675_2026Fall_codes
```

### 2. 创建虚拟环境

```bash
conda create -n ml python=3.9
conda activate ml
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

## 主要依赖

| 包名 | 用途 |
|------|------|
| `numpy` | 数值计算 |
| `pandas` | 数据处理 |
| `matplotlib` / `plotly` | 数据可视化 |
| `scikit-learn` | 经典机器学习算法 |
| `torch` / `torchvision` | 深度学习框架 |
| `datasets` / `huggingface_hub` | Hugging Face 生态 |
| `tiktoken` | Tokenization |
| `gradio` | 交互式 ML 演示 |
| `otter-grader` | 作业自动批改 |

---

## 作业总览

| 作业 | 截止日期 | 内容 |
|------|----------|------|
| **HW0** (Demo) | 9月27日 11:59 PM | 环境配置 + 提交流程演练 |
| **HW1** | 9月19日 11:59 PM | 图像变换 + 线性分类 + 数学基础 (线性代数/微积分/概率) |
| **HW2** | 10月17日 11:59 PM | Kaggle 竞技场 + 线性回归 / MLE vs MAP |
| **HW3** | 11月7日 11:59 PM | 反向传播 + Adam/AdamW 优化器 |
| **HW4** | 11月21日 11:59 PM | DNA/音频分类 + ResNet & Transformer 论文阅读 |
| **HW5** | (未标注) | LLM 微调 (Qwen2.5-0.5B-Instruct) |

### 各作业详细内容

#### HW1 — 图像变换与线性分类 (三部分)
- **Coding 1.1** (`fashion_pt_1.ipynb`)：NumPy / Pandas / Plotly 数据处理与可视化
- **Coding 1.2** (`fashion_pt_2.ipynb`)：图像变换（旋转、翻转、模糊）与线性分类器
- **Written** (`hw1_student.tex`)：
  - 线性代数：方程组求解、特征分解与矩阵幂极限、SVD 最大拉伸方向、图像翻转变换矩阵推导
  - 微积分：一阶/二阶偏导数、临界点与最小值、复合函数求导、递归表达式链式法则
  - 概率：条件均匀分布、最近邻弧长期望、贝叶斯癌症筛查、圆排列期望

#### HW2 — Kaggle 竞技场 (三部分)
- **Coding Warmup** (`arena_warmup.ipynb`)：LMArena 基线模型构建
- **Coding Style Control** (`arena_style_control.ipynb`)：基于 Warmup 的风格控制任务
- **Written** (`written.tex`)：
  - 线性回归残差之和为零的证明、最小二乘对异常值的敏感性
  - 加权线性回归的矩阵形式、梯度推导、闭式解及可逆性条件
  - Online K-Means 与 Batch K-Means 的对比、目标函数单调性证明
  - MLE vs MAP：似然函数、Beta 先验/后验分布、正则化视角

#### HW3 — 反向传播与优化器 (两部分)
- **Coding** (`hw3.ipynb`)：优化器实现与反向传播
- **Written** (`hw3_written.tex`)：
  - 计算图构建与 adjoint 梯度手工计算
  - 优化器综述：Momentum / AdaGrad / RMSProp 的更新公式与设计动机
  - Adam 算法分析：大梯度处理机制、偏置校正溯源
  - AdamW 解耦权重衰减：与 L2 正则化的区别、泛化优势与超参数敏感性
  - 数值计算：给定标量目标函数，逐步计算 Adam/AdamW 的 $\theta_1$, $\theta_2$

#### HW4 — 论文阅读与现代架构 (三部分)
- **Coding 4.1** (`hw4_part1.ipynb`)：DNA 序列分类（基因组学）
- **Coding 4.2** (`hw4_part2.ipynb`)：音频分类（UrbanSound8K 数据集）
- **Written** (`hw4_paper_question_student.tex`)：
  - **ResNet (Deep Residual Learning)**：退化问题 vs 过拟合、残差学习动机、shortcut 连接实现 (identity/projection)、参数效率对比
  - **Transformer (Attention Is All You Need)**：Encoder/Decoder 职责、自注意力与交叉注意力中 Q/K/V 的来源、缩放点积注意力的 $\frac{1}{\sqrt{d_k}}$ 原理、多头注意力的优势、Masking 机制、位置编码、BLEU/Perplexity 指标、Vision Transformer 适配

#### HW5 — LLM 微调 (一部分)
- **Coding** (`finetuning_tutorial.ipynb`)：使用 HuggingFace `transformers` + `trl` 对 `Qwen/Qwen2.5-0.5B-Instruct` 做全量微调
- **任务**：让模型在 CS1675 考试题上表现良好，同时保持通用知识能力
- **评估**：隐藏测试集 = CS1675 考试题 + 通用知识题（检测灾难性遗忘）
- **提交**：Kaggle 竞赛平台

---

## 作业规则

### 1. Honor Code（诚信声明）

每份书面作业必须**手写并签名**以下声明：

> "I certify that all solutions in this document are entirely my own and that I have not looked at anyone else's solution. I have given credit to all external sources I consulted."

### 2. 提交方式

| 部分 | 平台 | 格式 |
|------|------|------|
| 书面题 (Written) | Gradescope | 单个 PDF，**每题另起一页** |
| 编程题 (Coding) | Gradescope | `.ipynb` 文件，通过 Otter Grader 批改 |

- 部分作业需附带模型文件（如 `classifier.joblib`），**不可更改模型文件名**
- **不要修改随机种子**
- 提交前确保 `save_models=True` 已设置

### 3. Slip Day 政策

- 迟交规则参见课程网站 Syllabus（`scupi-ml.org/fa26/syllabus/#slip-days`）
- **超出 Slip Day 政策的迟交一律不接受**
- 建议提前数小时提交，避免最后时刻的意外问题

### 4. 作答规范

- HW3 / HW4 书面部分：自由回答题控制在 **1-3 句话**，强烈不建议超长回答
- HW4 强调：重点在于培养**有方法地阅读研究论文**的能力（问题 → 现有方案 → 贡献 → 方法 → 局限），而非记忆细节

### 5. Google Colab 环境

- 所有编程作业需兼容 **Google Colab**，路径统一为 `cs1675/hw/hwX`
- 每个 notebook 顶部有 Colab 挂载 Google Drive 的配置代码

### 6. HW5 特别限制

| 可以修改 | 不可修改 |
|----------|----------|
| 解析逻辑 (`parse_choice_from_boxed`) | 模型架构（必须用 Qwen2.5-0.5B-Instruct） |
| 训练/测试数据集混合 | Colab 兼容性 |
| 推理策略（解码方式、多数投票等） | — |
| Prompt 工程（CoT、System Prompt 等） | — |

---

## 作业提交

作业使用 [Blackboard](https://pibb.scu.edu.cn/) 进行批改。详细提交说明请参阅课程网站。

## 参考资源

- [课程网站](https://scupi-ml.org/fa26/)
- [CS189 (UC Berkeley) - 原版课程](https://www.eecs189.org/)
