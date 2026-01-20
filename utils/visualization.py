import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


figs_dir = Path(os.path.abspath("./figures"))
figs_dir.mkdir(parents=True, exist_ok=True)

# 数据分布直方图
def histplot(data: pd.DataFrame, x: list, y: str, title: str, fig_name: str) -> None:
    """绘制数据分布直方图

    Args:
        data (pd.DataFrame): 数据
        x (list): x轴变量
        y (str): y轴变量
        title (str): 图表标题
        fig_name (str): 图表名称
    """
    x_var = x.copy()
    save_path = Path(os.path.join(figs_dir, fig_name))
    x_var.extend(y)
    total_num = len(x_var)
    each_row = 5
    rows = total_num // each_row + 1 if total_num % each_row else total_num // each_row

    plt.figure(figsize=(20, 4 * rows))
    for i, col in enumerate(x_var):
        plt.subplot(rows, each_row, i + 1)
        sns.histplot(data[col], kde=True, bins=20)
        plt.title(f"{col}分布直方图")
        plt.xlabel("值")
        plt.ylabel("计数")
    plt.tight_layout()
    plt.suptitle(title)
    plt.savefig(save_path)
    plt.close()

# 数据箱型线图
def boxplot(data:pd.DataFrame, x:list, y:list, title:str, fig_name:str) -> None:
    """绘制数据箱型线图

    Args:
        data (pd.DataFrame): 数据
        x (list): x轴变量
        y (list): y轴变量
        title (str): 图表标题
        fig_name (str): 图表名称
    """
    x_var = x.copy()
    x_var.extend(y)
    data_box = MinMaxScaler().fit_transform(data[x_var])
    data_box = pd.DataFrame(data_box, columns=x_var)
    save_path = Path(os.path.join(figs_dir, fig_name))
    # print(data_box)
    # print(data_box.dtypes)
    # print(data_box.describe())
    plt.figure(figsize=(20, 10))
    sns.boxplot(data=data_box, orient="h")
    plt.xticks(rotation=45)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()