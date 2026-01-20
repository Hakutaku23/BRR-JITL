import os
import yaml
import pandas as pd

from pathlib import Path
from typing import Tuple


def load_config(config_path:Path) -> dict:
    """Loads config file

    Args:
        config_path (Path): path to config file

    Returns:
        dict: config
    """

    config_path = Path(config_path)
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def get_vars(config_path:Path) -> Tuple[list, list]:
    """Gets variables from config file
    Args:
        config_path (Path): path to config file

    Returns:
        Tuple[list, list]: x, y
    """

    config = load_config(config_path)
    x = config["x"]
    y = config["y"]
    return x, y

def load_data(data_path:Path) -> pd.DataFrame:
    """Loads data from a file
    
    Args:
        data_path (Path): path to data file

    Returns:
        pd.DataFrame: data
    """
    
    data_path = Path(data_path)

    if not os.path.exists(data_path): raise ValueError(f"{data_path} does not exist")
    if data_path.suffix == ".csv":
        data = pd.read_csv(data_path, index_col=None)
    elif data_path.suffix == ".parquet":
        data = pd.read_parquet(data_path)
    elif data_path.suffix == ".xlsx":
        data = pd.read_excel(data_path, index_col=None)
    else:
        raise ValueError(f"{data_path} is not a valid file type")
    
    return data