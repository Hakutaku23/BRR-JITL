import os
import matplotlib.pyplot as plt

from pathlib import Path
from numpy import ndarray
from .tools import fprint

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def plot_fig(y_true:ndarray, y_pred:ndarray, save_path:Path=None) -> None:
    """
    描述: 绘制预测结果与真实值的对比图
    @param y_true: 真实标签数据
    @param y_pred: 预测标签数据
    @param save_path: 保存路径，若为None则保存到默认路径
    @return: None
    """
    
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, label='真实值', color='blue')
    plt.plot(y_pred, label='预测值', color='orange')
    plt.title('预测结果与真实值对比')
    plt.xlabel('样本索引')
    plt.ylabel('标签值')
    plt.legend()
    
    if save_path:
        if save_path.is_dir():
            if not os.path.exists(save_path.parent):
                os.makedirs(save_path.parent)
            save_path = os.path.join(save_path, '真实值预测值对比.png')
        else:
            if save_path.suffix != '.png':
                save_path = save_path.with_suffix('.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        save_path = Path(os.path.join(os.getcwd(), "figures"))
        if not save_path.exists():
            os.makedirs(save_path)
        save_path = save_path / '真实值预测值对比.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()

    fprint(f"图像已保存到: {save_path}")

def plot_R2_MAE_MSE_MAPE(R2, MAE, MSE, MAPE, start_k:int=5, save_path:Path=None):

    plt.figure(figsize=(12, 6))
    plt.subplot(2, 2, 1)
    plt.plot(range(start_k, len(R2)+start_k), R2)
    plt.xlabel('k')
    plt.ylabel('R2')
    plt.title('R2')
    plt.grid()

    plt.subplot(2, 2, 2)    
    plt.plot(range(start_k, len(MAE)+start_k), MAE)
    plt.xlabel('k')
    plt.ylabel('MAE')
    plt.title('MAE')
    plt.grid()

    plt.subplot(2, 2, 3)
    plt.plot(range(start_k, len(MSE)+start_k), MSE)
    plt.xlabel('k')
    plt.ylabel('MSE')
    plt.title('MSE')
    plt.grid()

    plt.subplot(2, 2, 4)
    plt.plot(range(start_k, len(MAPE)+start_k), MAPE)
    plt.xlabel('k')
    plt.ylabel('MAPE')
    plt.title('MAPE')
    plt.grid()

    plt.tight_layout()

    if save_path:
        if save_path.is_dir():
            if not os.path.exists(save_path.parent):
                os.makedirs(save_path.parent)
            save_path = os.path.join(save_path, 'TopK各特征对比.png')
        else:
            if save_path.suffix != '.png':
                save_path = save_path.with_suffix('.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        save_path = Path(os.path.join(os.getcwd(), "figures"))
        if not save_path.exists():
            os.makedirs(save_path)
        save_path = save_path / 'TopK各特征对比.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    fprint(f"图像已保存到: {save_path}")
    plt.close()