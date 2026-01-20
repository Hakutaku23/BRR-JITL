import numpy as np

from sklearn.feature_selection import mutual_info_regression
from typing import Tuple
from .database import Database


def select_features_with_mutual_info(x:np.ndarray, y:np.ndarray, top_k:int=10) -> np.ndarray:

    """
    根据互信息选择互信息最强的前topk个特征
    @param x: 特征数据
    @param y: 标签数据
    @param top_k: 选择的个数
    @return: 筛选后的特征数据
    """
    mutual_info = mutual_info_regression(x, y)
    mutual_info_tok_k = np.argsort(mutual_info)[::-1][:top_k]
    return x[:, mutual_info_tok_k], y
# 在历史数据库中查询与新数据最相似的样本
def compute_distance(
    X: np.ndarray,
    x_new: np.ndarray,
    metric: str,
    feature_weights: np.ndarray = None,
    inv_cov: np.ndarray = None,
):
    if metric == "euclidean":
        return np.linalg.norm(X - x_new, axis=1)

    elif metric == "manhattan":
        return np.sum(np.abs(X - x_new), axis=1)

    elif metric == "cosine":
        X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
        x_norm = x_new / np.linalg.norm(x_new)
        return 1.0 - X_norm @ x_norm

    elif metric == "mahalanobis":
        if inv_cov is None:
            raise ValueError("Mahalanobis distance requires inv_cov")
        diff = X - x_new
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))

    elif metric == "weighted_euclidean":
        if feature_weights is None:
            raise ValueError("Weighted distance requires feature_weights")
        diff = X - x_new
        return np.sqrt(np.sum(feature_weights * diff**2, axis=1))

    else:
        raise ValueError(f"Unknown distance metric: {metric}")

def find_similar(
    x_new: np.ndarray,
    history: Database,
    k: int = 30,
    min_samples: int = 5,
    multiplier: int = 3,
    distance_metric: str = "euclidean",
    feature_weights: np.ndarray = None,
    inv_cov: np.ndarray = None,
):

    x_new = np.asarray(x_new).ravel()
    X = history.x
    Y = history.y

    dist = compute_distance(
        X, x_new,
        metric=distance_metric,
        feature_weights=feature_weights,
        inv_cov=inv_cov
    )

    n_database = len(history)
    k_candidate = min(k * multiplier if multiplier != -1 else k, n_database)
    candidate_idx = np.argpartition(dist, k_candidate - 1)[:k_candidate]
    candidate_dist = dist[candidate_idx]

    if multiplier == -1:
        selected_idx = candidate_idx[np.argsort(candidate_dist)[:k]]
    else:
        min_dist = candidate_dist.min()
        threshold = min_dist * multiplier
        valid_mask = candidate_dist <= threshold
        valid_idx = candidate_idx[valid_mask]

        if len(valid_idx) >= k:
            selected_idx = valid_idx[np.argsort(dist[valid_idx])[:k]]
        elif len(valid_idx) < min_samples:
            selected_idx = candidate_idx[np.argsort(candidate_dist)[:min_samples]]
        else:
            selected_idx = valid_idx[np.argsort(dist[valid_idx])]

    return X[selected_idx], Y[selected_idx].ravel(), selected_idx

def find_similar_distance(x_new:np.ndarray, history: Database, k:int=30, min_samples:int=5, multiplier:int=3) -> Tuple[np.ndarray, np.ndarray]:

    """
    通过欧式距离方法寻找最相似的样本
    @param x_new: 新数据集
    @param history: 历史数据库
    @param k: 寻找最相似的样本的个数
    @param min_samples: 最小样本数
    @param multiplier: 阈值乘数，设为 -1 时不使用动态阈值
    @return: 最相似的样本
    """
    from scipy.spatial import distance
    col = x_new.shape[1]
    dist = []
    for i in range(len(history)):
        dist.append(distance.euclidean(x_new[0], history.x[i]))
    D0 = np.array(dist, dtype=np.float64)
    D1 = D0.reshape(len(history), 1)
    x_DB1 = np.append(history.x, D1, axis=1)
    x_DB1 = np.append(x_DB1, history.y, axis=1)
    n_DB = x_DB1[np.argsort(x_DB1[:, col])]
    if np.count_nonzero(n_DB[:, -2] <= (n_DB[0, -2] * multiplier)) > k:
        data_r = n_DB[0:k, :]
    elif np.count_nonzero(n_DB[:, -2] <= (n_DB[0, -2] * multiplier)) <= min_samples:
        data_r = n_DB[0:min_samples, :]
    else:
        data_r = n_DB[n_DB[:, -2] <= (n_DB[0, -2] * multiplier)]
    return data_r[:, :col], data_r[:, -1]