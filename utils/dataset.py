import pickle
import datetime
import numpy as np
import pandas as pd

from typing import Optional
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from .loader import load_data, get_vars

map_dict = {
    "外补稀释蒸汽量量": "External supplementary dilution steam",
    "反应内取保护蒸汽量": "The amount of protective steam in the reaction",
    "待生汽提段(上部)": "Reactive stripping section (upper)",
    "待生汽提段(下部)": "Reactive stripping section (lower)",
    "甲醇进料量": "Methanol feed rate",
    "蒸汽配入率": "Steam dispensing rate",
    "反应温度": "Reaction temperature",
    "反应压力": "Reaction pressure",
    "再生温度": "Regeneration temperature",
    "再生压力": "Regeneration pressure",
    "反应器密相藏量": "Reactor dense phase storage",
    "再生器密相藏量": "Regenerator dense phase storage",
    "反应一旋入口线速": "Reaction first spinner inlet linear velocity",
    "再生一旋入口线速": "Regeneration first spinner inlet linear velocity",
    "进入再生器风量": "Entering the regenerator air flow rate",
    "主风放空量": "Main air vent",
    "主风放空阀位": "Main air vent valve position",
    "再生器烧焦总风量": "Regenerator scorch total air flow rate",
    "再生滑阀阀位": "Regeneration spool value position",
    "双动滑阀A阀位": "Double-acting slide valve A position",
    "双动滑阀B阀位": "Double-acting slide valve B position",
    "生焦率": "Coke rate",
    "待生定碳": "Pending carbon determination"
}

# 原始映射字典
map_sample = {
    "外补稀释蒸汽量量": "Fsteam, dil",
    "反应内取保护蒸汽量": "Fsteam, prot",
    "待生汽提段(上部)": "Tstr, up",
    "待生汽提段(下部)": "Tstr, low",
    "甲醇进料量": "FmeOH",
    "蒸汽配入率": "Rsteam/MeOH",
    "反应温度": "Trx",
    "反应压力": "Prx",
    "再生温度": "Treg",
    "再生压力": "Preg",
    "反应器密相藏量": "Mcat ,dp, rx",
    "再生器密相藏量": "Mcat ,dp, reg",
    "反应一旋入口线速": "υcyl, rx",
    "再生一旋入口线速": "υcyl, reg",
    "进入再生器风量":  "Fair, reg, in",
    "主风放空量": "Fair, vent",
    "主风放空阀位": "uvent",
    "再生器烧焦总风量": "Fair, reg, tot",
    "再生滑阀阀位": "usv, reg",
    "双动滑阀A阀位": "usv, A",
    "双动滑阀B阀位": "usv, B",
    "生焦率": "rcoke",
    "待生定碳": "wcoke, spent"
}

# 希腊字母到LaTeX命令的映射（可根据需要扩展）
greek_letter_map = {
    'υ': r'\upsilon',  # 使用原始字符串r""，避免\被解析为转义符
    'μ': r'\mu',
    'σ': r'\sigma',
    'τ': r'\tau',
    'α': r'\alpha',
    'β': r'\beta'
}



def convert_to_latex_label(label_str):
    """
    将英文简称转换为matplotlib支持的LaTeX格式标签
    :param label_str: 原始英文简称（如"wcoke, spent"）
    # 修复：注释中的\转义为\\，或改用文字描述
    :return: LaTeX格式字符串（如"$w_{\\mathit{coke, spent}}$"）
    """
    if not label_str:
        return ""
    
    prefix = label_str[0]
    subscript_part = label_str[1:].strip()
    
    if prefix in greek_letter_map:
        prefix_latex = greek_letter_map[prefix]
    else:
        prefix_latex = prefix
    
    if subscript_part:
        # 方案1：使用原始字符串（推荐，最简洁）
        latex_label = fr"${prefix_latex}_{{\mathit{{{subscript_part}}}}}$"
        # 方案2：转义所有\为\\（等价写法）
        # latex_label = f"${prefix_latex}_{{\\mathit{{{subscript_part}}}}}$"
    else:
        latex_label = fr"$\mathit{{{prefix_latex}}}$"
    
    return latex_label

# 转换整个字典为LaTeX格式
map_latex = {
    chinese_name: convert_to_latex_label(eng_abbr)
    for chinese_name, eng_abbr in map_sample.items()
}

class DataLoader:

    def __init__(self, data_path:Optional[Path]=None, config_path:Optional[Path]=None, **kwargs) -> None:

        test_size = kwargs.pop('test_size', 0.2)
        random_state = kwargs.pop('random_state', 42)
        self.__data = load_data(data_path) if data_path else None
        self.__x, self.__y = get_vars(config_path) if config_path else (None, None)
        if self.__data is not None and self.__x is not None and self.__y is not None:
            X = self.__data[self.__x].values
            y = self.__data[self.__y].values
            self.__X_DB, self.__X, self.__Y_DB, self.__Y = train_test_split(X, y, test_size=test_size, random_state=random_state, **kwargs)
            self.__map_x = [map_dict[k] for k in self.__x]
            self.__map_y = [map_dict[k] for k in self.__y]

    def loads(self, data_path:Path) -> None:

        try:
            with open(data_path, 'rb') as f:
                state = pickle.load(f)
            
            # 恢复所有关键属性
            self.__dict__.update(state)
            
        except Exception as e:
            raise RuntimeError(f"Failed to load DataLoader state: {str(e)}")

    def dumps(self, data_path:Path) -> None:

        try:
            # 收集需要保存的状态
            state = {
                '_DataLoader__data': self.__data,
                '_DataLoader__x': self.__x,
                '_DataLoader__y': self.__y,
                '_DataLoader__X': self.__X,
                '_DataLoader__Y': self.__Y,
                '_DataLoader__X_DB': self.__X_DB,
                '_DataLoader__Y_DB': self.__Y_DB,
                '_DataLoader__map_x': self.__map_x,
                '_DataLoader__map_y': self.__map_y
            }
            
            with open(data_path, 'wb') as f:
                pickle.dump(state, f)
                
        except Exception as e:
            raise RuntimeError(f"Failed to dump DataLoader state: {str(e)}")

    def update(self, x:np.ndarray, y:np.ndarray) -> None:

        self.__X_DB = np.append(self.__X_DB, x.reshape(1, -1), axis=0)
        self.__Y_DB = np.append(self.__Y_DB, y.reshape(1, -1), axis=0)

    def copy(self):
        new_loader = DataLoader.__new__(DataLoader)
        new_loader.__data = self.__data.copy() if self.__data is not None else None
        new_loader.__x = self.__x[:]
        new_loader.__y = self.__y[:]
        new_loader.__X = self.__X.copy() if self.__X is not None else None
        new_loader.__Y = self.__Y.copy() if self.__Y is not None else None
        new_loader.__X_DB = self.__X_DB.copy() if self.__X_DB is not None else None
        new_loader.__Y_DB = self.__Y_DB.copy() if self.__Y_DB is not None else None
        new_loader.__map_x = self.__map_x[:]
        new_loader.__map_y = self.__map_y[:]
        
        return new_loader

    @property
    def x(self) -> list:

        return self.__x

    @property
    def y(self) -> list:

        return self.__y
    
    @property
    def X(self) -> np.ndarray:

        return self.__X
    
    @property
    def Y(self) -> np.ndarray:

        return self.__Y
    
    @property
    def X_DB(self) -> np.ndarray:
        return self.__X_DB
    
    @property
    def Y_DB(self) -> np.ndarray:
        return self.__Y_DB
    
    @property
    def map_x(self) -> list:
        return self.__map_x
    
    @property
    def map_y(self) -> list:
        return self.__map_y
    

class DataAnalyzer:

    def __init__(self, df:pd.DataFrame, timestamp_col:str, windows_size:int) -> None:
        self.__data = df
        self.__count = int(datetime.timedelta(hours=windows_size).total_seconds() / 60)
        self.__timestamps = df[timestamp_col].values
        self.__windows_size = windows_size

    # 创建一个迭代器
    def __iter__(self):
        
        for i in range(len(self.__data) - self.__count + 1):
            start_time = self.__timestamps[i]
            end_time = start_time + np.timedelta64(self.__windows_size, "h")
            window_df = self.__data.loc[(self.__timestamps >= start_time) & (self.__timestamps < end_time)]
            yield start_time, window_df

    def __next__(self):
        return next(self.__iter__())
    
    def __len__(self):
        return len(self.__data) - self.__count + 1