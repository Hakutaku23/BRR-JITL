import time
import queue
from multiprocessing import Pool, cpu_count, Queue, Process
from functools import partial

import os 
import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from utils.loader import load_data
from statsmodels.tsa.stattools import adfuller


def load_data_from_dir(file_dir:Path) -> pd.DataFrame:

    files = [Path(os.path.join(file_dir, file)) for file in os.listdir(file_dir)]
    dfs = []
    for f in files:
        df = load_data(f)
        # 将除去Timestamp列的其他所有列转换为float类型，不可转换的替换为Nan
        df[df.columns[1:]] = df[df.columns[1:]].apply(lambda x: pd.to_numeric(x, errors='coerce'))
        # # 将Timestamp列转换为datetime类型
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        dfs.append(df)
    df = pd.concat(dfs)
    print(f"数据集维度为 {df.shape}")

    return df

def data_prepare(file_dir:Path) -> pd.DataFrame:

    df = load_data_from_dir(file_dir)
    columns = df.columns.tolist()
    columns = [c.split(".")[0] for c in columns]
    columns_unique = []
    for col in columns:
        if col.startswith("1190"):
            columns_unique.append(col[4:])
        else:
            columns_unique.append(col)
    df.columns = columns_unique
    print(df.columns)
    df = df.dropna(how="any")

    Timestamp = df["Timestamp"].copy()
    FI1122 = df["FI1122"].copy()
    PIC1110 = df["PIC1110"].copy()
    FIC1102 = df["FIC1102"].copy()
    FI1160 = df["FI1160"].copy()
    FIC1104A = df["FIC1104A"].copy()
    FIC1105A = df["FIC1105A"].copy()
    FIC1113A = df["FIC1113A"].copy()
    TIC1101 = df["TIC1101"].copy()
    PI1101D = df["PI1101D"].copy()
    TI1134B = df["TI1134B"].copy()
    PIC1110 = df["PIC1110"].copy()
    WIC1101 = df["WIC1101"].copy()
    WI1104 = df["WI1104"].copy()
    FIC1121A = df["FIC1121A"].copy()
    FIC1116 = df["FIC1116"].copy()
    ZS1 = df["ZS1"].copy() 

    total_coking_air = FIC1121A + FIC1116 - FI1122
    steam_blending_rate = (FIC1102 + FI1160 + FIC1104A + FIC1105A + FIC1113A + 6.37) / (FIC1102 + FI1160 + FIC1104A + FIC1105A + FIC1113A) * 100
    coking_rate = total_coking_air / 7.75 / 10

    df = pd.concat([Timestamp, FI1160, steam_blending_rate, WI1104, ZS1, FIC1121A, FI1122, total_coking_air, PIC1110, coking_rate, TIC1101, PI1101D, TI1134B, WIC1101], axis=1)
    df.columns = ["Timestamp", "FI1160", "steam_blending_rate", "WI1104", "ZS1", "FIC1121A", "FI1122", "total_coking_air", "PIC1110", "coking_rate", "TIC1101", "PI1101D", "TI1134B", "WIC1101"]

    return df

def find_continuous_48h_window(df, timestamp_col='Timestamp', max_timer:int=48, min_continuity=0.9, interval=60, tolerance=0.1):
    """
    寻找满足最小连续性要求的48小时窗口
    
    参数:
        df: DataFrame
        timestamp_col: 时间戳列名
        min_continuity: 最小连续性比例（0-1）
        interval: 目标时间间隔（秒）
        tolerance: 允许的误差范围（秒）
        
    返回:
        满足连续性要求的48小时窗口数据
    """
    # 确保时间戳已排序
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    timestamps = df[timestamp_col]
    count = int(datetime.timedelta(hours=max_timer).total_seconds() / interval)
    
    # 滑动窗口
    for start_idx in range(len(df)):
        # 找到48小时后的时间点
        start_time = timestamps[start_idx]
        end_time = start_time + datetime.timedelta(hours=max_timer)
        
        # 查找结束索引
        end_idx = start_idx
        while end_idx < len(timestamps) and timestamps[end_idx] <= end_time:
            end_idx += 1
        if end_idx >= len(timestamps):
            break
        
        # 提取窗口数据
        window_df = df.iloc[start_idx:end_idx]
        
        # 计算连续性
        continuity_ratio = calculate_continuity_ratio(
            window_df, timestamp_col, interval, tolerance
        )

        print(f"当前窗口的连续性比例：{continuity_ratio:.2%}, 窗口长度：{len(window_df)}, 开始时间：{start_time}, 结束时间：{timestamps[end_idx - 1]}\r", end="")
        
        # 检查是否满足要求
        if continuity_ratio >= min_continuity and len(window_df) >= count:
            return window_df
    
    print("未找到满足连续性要求的48小时窗口")
    return pd.DataFrame()

def calculate_continuity_ratio(df, timestamp_col, interval=1, tolerance=0.1):
    """
    计算时间段内的连续性比例
    
    参数:
        df: DataFrame
        timestamp_col: 时间戳列名
        interval: 目标时间间隔（秒）
        tolerance: 允许的误差范围（秒）
        
    返回:
        连续性比例（0-1）
    """
    if len(df) < 2:
        return 0.0
    
    timestamps = df[timestamp_col]
    time_diffs = timestamps.diff().iloc[1:].dt.total_seconds()
    
    # 计算在容差范围内的比例
    valid_diffs = time_diffs[
        (time_diffs >= interval - tolerance) & 
        (time_diffs <= interval + tolerance)
    ]
    
    return len(valid_diffs) / len(time_diffs)

def calculate_adf_value(col:np.ndarray) -> int:
    if np.var(col) < 1e-6:  # 避免零方差数据
        return 0
    try:
        adf_result = adfuller(col, regression="c", autolag="BIC")
        ADF = adf_result[0]
        P_value = adf_result[1]
        Critical_Values_01 = adf_result[4]["1%"]
        Critical_Values_05 = adf_result[4]["5%"]
        Critical_Values_10 = adf_result[4]["10%"]

        if P_value > 0.05 and ADF > Critical_Values_05:
            return 1
        else:
            return 0
    except:
        return 0

def process_chunk(start_time:datetime.datetime, chunk:pd.Series) -> tuple:

    adf_dict = {}
    for col in chunk.columns:
        if col == "Timestamp":
            continue
        adf_dict[col] = calculate_adf_value(chunk[col].values)

    return (start_time, adf_dict)

def calculate_adf_value_with_window(df:pd.DataFrame, timestamp_col:str="Timestamp", window:int=48, start:int=0, end:int=-1) -> pd.DataFrame:

    count = int(datetime.timedelta(hours=window).total_seconds() / 60)
    if end == -1:
        end = len(df) - count
    if start >= end:
        raise ValueError("start index must be less than end index")
    if end > len(df) - count:
        raise ValueError("end index must be less than dataframe length minus count")
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    timestamps = df[timestamp_col]
    adf_dict = {}
    for i in tqdm(range(start, end), desc="ADF检验进度", unit="rows", ncols=80):
        start_time = timestamps[i]
        end_time = start_time + datetime.timedelta(hours=window)
        window_df = df.loc[(timestamps >= start_time) & (timestamps < end_time)]
        start_time, temp_adf_dict = process_chunk(start_time, window_df)
        adf_dict[start_time] = temp_adf_dict
        # if i == 5000:
        #     break
    adf_df = pd.DataFrame.from_dict(adf_dict, orient="index")
    return adf_df

def producer(
    df: pd.DataFrame, 
    timestamp_col: str = "Timestamp", 
    window: int = 48, 
    start: int = 0, 
    end: int = -1,
    task_queue: Queue = None,
    n_processes: int = cpu_count()
) -> pd.DataFrame:
    """
    使用多进程计算ADF值的函数
    
    参数:
    df: 输入数据框
    timestamp_col: 时间戳列名
    window: 时间窗口大小(小时)
    start: 起始索引
    end: 结束索引
    n_processes: 进程数，默认为CPU核心数
    
    返回:
    包含ADF检验结果的数据框
    """
    count = int(datetime.timedelta(hours=window).total_seconds() / 60)
    if end == -1:
        end = len(df) - count
    if start >= end:
        raise ValueError("start index must be less than end index")
    if end > len(df) - count:
        raise ValueError("end index must be less than dataframe length minus count")
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    timestamps = df[timestamp_col]
    # adf_dict = {}
    for i in tqdm(range(start, end), desc="ADF检验进度", unit="rows", ncols=80):
        start_time = timestamps[i]
        end_time = start_time + datetime.timedelta(hours=window)
        window_df = df.loc[(timestamps >= start_time) & (timestamps < end_time)]
        while task_queue.full():
            time.sleep(0.1)
        task_queue.put((start_time, window_df))
        # start_time, temp_adf_dict = process_chunk(start_time, window_df)
        # adf_dict[start_time] = temp_adf_dict
        # if i == 5000:
        #     break
    # adf_df = pd.DataFrame.from_dict(adf_dict, orient="index")
    # return adf_df
    for _ in range(n_processes):
        task_queue.put(None)

def consumer(task_queue:Queue, result_queue:Queue):
    while True:
        try:
            task = task_queue.get()
            if task is None:
                break
            start_time, window_df = task
            temp_adf_dict = process_chunk(start_time, window_df)
            result_queue.put((start_time, temp_adf_dict))
        except Exception as e:
            print(f"Error in consumer: {e}")
            continue

def calculate_adf_value_with_window_producer_consumer(
    df: pd.DataFrame, 
    timestamp_col: str = "Timestamp", 
    window: int = 48, 
    start: int = 0, 
    end: int = -1,
    n_processes: int = None
) -> pd.DataFrame:

    if n_processes is None:
        n_processes = cpu_count()
    task_queue = Queue(maxsize=n_processes*2)
    result_queue = Queue()

    producer_process = Process(
        target=producer,
        args=(df, timestamp_col, window, start, end, task_queue, n_processes)
    )
    producer_process.start()

    consumers: list[Process] = []
    for _ in range(n_processes):
        consumer_process = Process(
            target=consumer,
            args=(task_queue, result_queue)
        )
        consumer_process.start()
        consumers.append(consumer_process)

    count = int(datetime.timedelta(hours=window).total_seconds() / 60)
    if end == -1:
        end = len(df) - count
    if start >= end:
        raise ValueError("start index must be less than end index")
    if end > len(df) - count:
        raise ValueError("end index must be less than dataframe length minus count")
    
    total_rows = end - start
    completed = 0
    adf_dict = {}
    while completed < total_rows:
        try:
            result = result_queue.get(timeout=1)
            start_time, temp_adf_dict = result
            adf_dict[start_time] = temp_adf_dict
            completed += 1
        except queue.Empty:
            if all(not consumer_process.is_alive() for consumer_process in consumers):
                break
            continue
    
    producer_process.join()
    for consumer_process in consumers:
        consumer_process.join()
    
    adf_df = pd.DataFrame.from_dict(adf_dict, orient="index")
    return adf_df


if __name__ == "__main__":

    df = data_prepare(Path("./opt"))

    result = calculate_adf_value_with_window_producer_consumer(
        df, 
        timestamp_col="Timestamp", 
        window=48,
        n_processes=20
    )
    print(result)