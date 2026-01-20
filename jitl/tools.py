import yaml
import datetime
import numpy as np
import pandas as pd

from typing import Dict, Tuple, Union
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .database import Database
from .models import Model
from .functions import find_similar, select_features_with_mutual_info, find_similar_distance


def nowtime_str() -> str:
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def fprint(*values, sep=' ', end='\n', file=None, flush=False) -> None:
    """
    describe: 打印函数，支持打印到文件
    @param values: 要打印的值
    @param sep: 分隔符
    @param end: 结尾字符
    @param file: 输出文件，默认为标准输出
    @param flush: 是否立即刷新输出缓冲区
    """
    
    print(f"[{nowtime_str()}]", *values, sep=sep, end=end, file=file, flush=flush)

def validate_model(y_pred:np.ndarray, y_test:np.ndarray) -> Dict[str, float]:
    """
    describe: 验证模型性能
    @param y_pred: 预测标签数据
    @param y_test: 测试标签数据
    @return: 模型评估指标字典
    """
    
    metrics = {
        'MAE': float('%.4f' % mean_absolute_error(y_test, y_pred)),
        'MSE': float('%.4f' % mean_squared_error(y_test, y_pred)),
        'R2': float('%.4f' % r2_score(y_test, y_pred)),
        'MAPE': float('%.4f' % mean_absolute_percentage_error(y_test, y_pred)),
        'MaxAE': float('%.4f' % np.max(np.abs(y_test - y_pred))),
    }

    fprint(f"模型评估指标:\n{pd.DataFrame(metrics, index=['值'])}")
    
    return metrics

def data_prepare(data_path:Path, parms_path:Path=None, scaler_type:str='standard', **kwargs) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Union[StandardScaler, MinMaxScaler]]:
    
    """
    describe: 准备数据集
    @param data_path: 数据文件路径
    @param parms_path: 参数文件路径
    @param scaler_type: 缩放器类型 ('standard' 或 'minmax')
    @return: 历史数据库、新数据集和缩放器
    """
    
    if not data_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    if data_path.suffix != '.xlsx' and data_path.suffix != '.csv':
        raise ValueError(f"数据文件格式错误: {data_path.suffix}, 仅支持 .xlsx 与 .csv 格式")
    
    if parms_path is not None:
        if not parms_path.exists():
            raise FileNotFoundError(f"参数文件不存在: {parms_path}")
        if parms_path.suffix != ".yaml":
            raise ValueError(f"参数文件格式错误: {parms_path.suffix}, 仅支持 .yaml 格式")

    if scaler_type not in ['standard', 'minmax']:
        raise ValueError(f"不支持的缩放器类型: {scaler_type}, 仅支持 'standard' 或 'minmax'")

    fprint("准备数据集")
    fprint(f"读取数据集文件{data_path}...")
    if data_path.suffix == '.xlsx':
        data = pd.read_excel(data_path, index_col=None)
    elif data_path.suffix == '.csv':
        data = pd.read_csv(data_path, index_col=None)
    data = data.dropna()
    fprint(f"数据集形状: {data.shape}")
    if parms_path is not None:
        fprint(f"读取参数文件{parms_path}...")
        params = yaml.safe_load(parms_path.read_text(encoding='utf-8'))
        fprint(f"参数: {params}")
        if len(params["y"]) != 1:
            raise ValueError(f"仅支持单目标预测, 参数文件中的 y 参数长度为 {len(params['y'])}")
        x = data[params["x"]].values
        y = data[params["y"]].values
    else:
        if "Timestamp" in data.columns:
            data = data.drop(columns=["Timestamp"])
        features = data.iloc[:,:-1]
        label = data.iloc[:,-1]
        fprint(f"数据集的特征列: {features.columns}")
        fprint(f"数据集的标签列: {label.name}")
        data_x = features.values
        data_y = label.values
        fprint(f"正在自动选择特征...")
        x, y = select_features_with_mutual_info(data_x, data_y, **kwargs)
        fprint(f"特征选择完成，数据集已更新，形状为{x.shape} {y.shape}")

    if scaler_type == 'standard':
        scale = StandardScaler()
    elif scaler_type == 'minmax':
        scale = MinMaxScaler()
        
    # x = scale.fit_transform(x)

    # 拆分数据集为历史数据和新数据
    x_history, x_new, y_history, y_new = train_test_split(x, y, shuffle=True, test_size=0.1, random_state=6)
    
    x_history = scale.fit_transform(x_history)
    
    y_history = y_history.reshape(len(y_history), 1)
    y_new = y_new.reshape(len(y_new), 1)

    return x_history, y_history, x_new, y_new, scale

def model_train_predict(
        database:Database, 
        x:np.ndarray, 
        scaler:Union[StandardScaler, MinMaxScaler], 
        model:Model=None, 
        y_test:np.ndarray=None, 
        **kwargs
        ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, Model]]:
    """
    describe: 训练模型并预测
    @param database: 数据库对象
    @param x: 特征数据
    @param y: 标签数据
    """

    model = Model() if model is None else model
    if scaler is not None:
        x = scaler.transform([x])
    x_train, y_train, _ = find_similar(x, database, **kwargs)
    # x_train, y_train = find_similar_distance(x, database, **kwargs)
    # x_train = scaler.transform(x_train)
    model.train(x_train, y_train)
    # x_scaler = scaler.transform([x])
    # y_pre = model.predict(x_scaler)
    y_pre = model.predict(x.reshape(1, -1), y_test=y_test)
    return y_pre, (x_train, y_train, model)