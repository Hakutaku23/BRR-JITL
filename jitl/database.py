import numpy as np

class Database:

    def __init__(self, features:np.ndarray, label:np.ndarray) -> None:
        
        self.__features = features.astype(np.float64)
        self.__label = label.astype(np.float64)

    def update(self, features:np.ndarray, label:np.ndarray) -> None:

        self.__features = np.append(self.__features, features.reshape(1, -1), axis=0)
        if label.ndim == 0:
            self.__label = np.append(self.__label, label)
        else:
            self.__label = np.append(self.__label, label.reshape(1, -1), axis=0)

    @property
    def x(self) -> np.ndarray:
        """
        describe: 获取特征数据
        @return: 特征数据
        """
        return self.__features
    
    @property
    def y(self) -> np.ndarray:
        """
        describe: 获取标签数据
        @return: 标签数据
        """
        return self.__label
    
    def __len__(self) -> int:
        return len(self.__features)