import numpy as np
from numpy import ndarray
from sklearn.metrics import r2_score
from sklearn.linear_model import (
    BayesianRidge, LinearRegression, Ridge, Lasso
)
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
import time
from typing import Optional
from scipy.spatial.distance import cdist


class Model:
    def __init__(self, model_type: str = "BRR", **model_params) -> None:
        """
        初始化回归模型
        
        Args:
            model_type: 模型类型标识符，支持以下选项:
                "BRR"   - 贝叶斯岭回归 (默认)
                "SVM"   - 支持向量机回归
                "PLS"   - 偏最小二乘回归
                "LS"    - 线性回归
                "GPR"   - 高斯过程回归
                "GRR"   - 岭回归
                "LASSO" - L1正则化回归
                "GBR"   - 梯度提升回归
            model_params: 模型特定的超参数
        """
        self.model_type = model_type
        self.model_params = model_params
        self.model = self._init_model()
        self.train_time: float = 0.0  # 记录训练耗时
        self.pred_time: float = 0.0   # 记录预测耗时
        self.last_uncertainty: Optional[ndarray] = None  # 存储不确定性估计

    def _init_model(self):
        """根据类型标识符初始化模型"""
        model_map = {
            "BRR": BayesianRidge,
            "SVM": SVR,
            "PLS": PLSRegression,
            "LS": LinearRegression,
            "GPR": GaussianProcessRegressor,
            "GRR": Ridge,
            "LASSO": Lasso,
            "GBR": GradientBoostingRegressor,
        }
        
        if self.model_type not in model_map:
            raise ValueError(f"未知模型类型: {self.model_type}. "
                             f"可用选项: {list(model_map.keys())}")
        
        # 使用自定义参数覆盖默认配置
        return model_map[self.model_type](**self.model_params)

    def train(self, x_train: ndarray, y_train: ndarray) -> None:
        """
        模型训练并记录训练时间
        
        Args:
            x_train: 训练特征数据 (n_samples, n_features)
            y_train: 训练标签数据 (n_samples,)
        """
        start_time = time.perf_counter()
        self.model.fit(x_train, y_train)
        self.train_time = time.perf_counter() - start_time

    def predict(self, x_test: ndarray, **kwargs) -> ndarray:
        """
        模型预测并记录预测时间
        
        Args:
            x_test: 测试特征数据 (n_samples, n_features)
            
        Returns:
            预测值数组 (n_samples,)
        """
        start_time = time.perf_counter()
        
        # 处理不同模型的不确定性估计
        if self.model_type == "BRR":
            y_pred, self.last_uncertainty = self.model.predict(x_test, return_std=True)
        elif self.model_type == "GPR":
            y_pred, self.last_uncertainty = self.model.predict(x_test, return_std=True)
        else:
            y_pred = self.model.predict(x_test)
            self.last_uncertainty = None  # 其他模型不支持不确定性估计
        
        self.pred_time = time.perf_counter() - start_time
        return y_pred

    def get_uncertainty(self) -> Optional[ndarray]:
        """
        获取最后一次预测的不确定性估计
        (仅BRR和GPR支持)
        
        Returns:
            标准差估计数组或None
        """
        return self.last_uncertainty
    

class JITLModel:

    def __init__(self, model_type: str = "BRR", **model_params) -> None:
        """
        初始化回归模型
        
        Args:
            model_type: 模型类型标识符，支持以下选项:
                "BRR"   - 贝叶斯岭回归 (默认)
                "SVM"   - 支持向量机回归
                "PLS"   - 偏最小二乘回归
                "LS"    - 最小二乘线性回归
                "GPR"   - 高斯过程回归
                "GRR"   - 岭回归
                "LASSO" - L1正则化回归
                "GBR"   - 梯度提升回归

            model_params: 模型特定的超参数
        """
        self.model_type = model_type
        self.model_params = model_params
        self.local_train_time = []
        self.local_evaluate_metrics = []
        self.local_uncertainty = []
        self._is_trained = False

    def train(self, x_train: ndarray, y_train: ndarray) -> None:
        """
        模型训练并记录训练时间
        
        Args:
            x_train: 训练特征数据 (n_samples, n_features)
            y_train: 训练标签数据 (n_samples,)
        """
        self.model = Model(self.model_type, **self.model_params)
        self.model.train(x_train, y_train)
        self.local_train_time.append(self.model.train_time)
        self._is_trained = True

    def predict(self, x_test: ndarray, y_test:np.ndarray) -> ndarray:
        """
        模型预测并记录预测时间
        
        Args:
            x_test: 测试特征数据 (n_samples, n_features)
            
        Returns:
            预测值数组 (n_samples,)
        """
        if not self._is_trained:
            raise ValueError("模型未训练")
        y_pred = self.model.predict(x_test)
        residuals = y_test - y_pred

        metrics = {
            "local_rmse": np.sqrt(np.mean(residuals**2)),
            "local_mae": np.mean(np.abs(residuals)),
            "residual_std": np.std(residuals)
        }

        self.local_evaluate_metrics.append(metrics)
        self.local_uncertainty.append(self.model.get_uncertainty())

        return y_pred