# JITL - Just-in-Time Learning Library

JITL是一个专注于工业过程建模和预测的机器学习库，特别实现了Just-in-Time Learning（及时学习）算法，用于处理动态工业过程中的回归任务。

## 项目结构

```
.
├── jitl/                  # 主要库目录
│   ├── __init__.py       # 库初始化文件
│   ├── database.py       # 历史数据库管理
│   ├── functions.py      # 核心算法函数
│   ├── models.py         # 回归模型封装
│   ├── tools.py          # 工具函数
│   └── visualization.py  # 可视化工具
├── utils/                # 辅助工具目录
│   ├── __init__.py       # 工具初始化文件
│   ├── dataset.py        # 数据集处理
│   ├── loader.py         # 数据加载器
│   └── visualization.py  # 额外可视化工具
├── requirements.txt      # 项目依赖
├── README.md             # 项目说明文档
└── *.ipynb               # 实验和分析笔记本
```

## 主要功能

### 核心模块

#### jitl.models
- 封装了多种回归模型：BRR、SVM、PLS、LS、GPR、GRR、LASSO、GBR
- 统一的接口设计，便于模型切换和比较
- 自动记录训练和预测时间
- 支持不确定性估计（部分模型）

#### jitl.functions
- 特征选择：基于互信息的特征选择
- 距离计算：支持多种距离度量（欧氏、曼哈顿、余弦、马氏距离等）
- 相似样本查找：在历史数据库中查找与新样本最相似的数据

#### jitl.database
- 高效的历史数据管理
- 支持数据更新和查询
- 特征和标签的统一存储

#### jitl.tools
- 模型验证：计算MAE、MSE、R2、MAPE等评估指标
- 数据准备：数据加载、预处理和缩放
- 工具函数：时间记录、格式化打印等

#### jitl.visualization
- 预测结果可视化
- 评估指标对比图
- 支持结果保存

### 辅助工具

#### utils.dataset
- 工业过程数据的特殊处理
- 变量名称映射和标准化
- LaTeX格式的标签生成（用于科学绘图）

## 安装

### 环境要求
- Python 3.12+

### 安装依赖

```bash
pip install -r requirements.txt
```

依赖包包括：
- numpy==2.3.0
- scipy==1.16.0
- scikit-learn==1.7.0
- matplotlib==3.10.3
- joblib==1.5.1
- pandas==2.3.0
- pyyaml==6.0.2
- seaborn==0.13.2

## 使用示例

### 基本使用流程

```python
from jitl.database import Database
from jitl.models import Model
from jitl.functions import find_similar
from jitl.tools import data_prepare, validate_model
import numpy as np

# 1. 准备数据
data_path = "path/to/your/data.xlsx"
x_train, x_test, y_train, y_test, scaler = data_prepare(data_path)

# 2. 创建历史数据库
history_db = Database(x_train, y_train)

# 3. 查找相似样本（JITL核心步骤）
x_new = x_test[0]  # 新的测试样本
x_similar, y_similar, indices = find_similar(x_new, history_db, k=30)

# 4. 训练模型
model = Model(model_type="BRR")  # 使用贝叶斯岭回归
model.train(x_similar, y_similar)

# 5. 预测
prediction = model.predict(x_new.reshape(1, -1))

# 6. 模型评估
metrics = validate_model(model.predict(x_test), y_test)
```

### 模型比较

```python
# 比较不同模型的性能
model_types = ["BRR", "SVM", "PLS", "GPR"]
results = {}

for model_type in model_types:
    model = Model(model_type=model_type)
    model.train(x_train, y_train)
    y_pred = model.predict(x_test)
    results[model_type] = validate_model(y_pred, y_test)

# 分析结果
best_model = max(results, key=lambda k: results[k]['R2'])
print(f"最佳模型: {best_model}, R2值: {results[best_model]['R2']}")
```

## 应用领域

JITL库特别适合以下应用场景：

1. **工业过程建模**：如化工、石化、电力等行业的过程预测和优化
2. **动态系统预测**：处理时变特性强的系统
3. **小样本学习**：在数据有限的情况下仍能获得较好的预测效果
4. **不确定性估计**：需要预测置信度的应用场景

## 实验与分析

项目包含多个Jupyter Notebook文件，用于不同方面的实验和分析：

- `Benchmark_Comparison_with_Alternative_Local_Models.ipynb`：与其他局部模型的基准比较
- `Distribution_Analysis_and_Transition_Phase_Identification.ipynb`：分布分析和过渡阶段识别
- `Parameter_Sensitivity_Analysis.ipynb`：参数敏感性分析
- `Sparsity_and_Feature_Importance_Analysis.ipynb`：稀疏性和特征重要性分析
- `Supplementary_experiments_*.ipynb`：补充实验

## 许可证

本项目仅供学术研究和学习使用。

## 联系方式

如有问题或建议，请联系项目维护者。

---

**版本信息**：
- 创建时间：2025/9/5
- Python版本：3.12.11
- 最后更新：2025/1/20