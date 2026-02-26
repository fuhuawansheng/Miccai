###############
# 根据得到的主分类的余弦级数进行kmneas聚类
# 输入：主分类的余弦级数
# 输出：聚类结果
import os
import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
from sklearnex import patch_sklearn
patch_sklearn()
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

from kneed import KneeLocator
import glob
import concurrent.futures
from scipy.signal import savgol_filter
import h5py
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import normalize  
from sklearn_extra.cluster import KMedoids  
from sklearn.metrics import pairwise_distances
import json

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')


class EvaluationMetrics:
    def __init__(self):
        self.silhouette = 0
        self.calinski_harabasz = 0
        self.davies_bouldin = 0

    def compute_metrics(self, data, labels):
        n_samples = data.shape[0]
        n_clusters = len(np.unique(labels))
        
        # 检查聚类数是否有效
        if n_clusters > 1 and n_clusters < n_samples:
            op = 0
            # print(f"计算评估指标: 样本数={n_samples}, 聚类数={n_clusters}")
            # self.silhouette = silhouette_score(data, labels)
            # self.calinski_harabasz = calinski_harabasz_score(data, labels)
            # self.davies_bouldin = davies_bouldin_score(data, labels)
        else:
            print(f"警告：样本数={n_samples}, 聚类数={n_clusters}，跳过评估指标计算")
            self.silhouette = 0
            self.calinski_harabasz = 0
            self.davies_bouldin = 0


# 方向标准化 ===
def normalize_fiber_direction(start, end, mid, q1, q3):
    """
    标准化纤维方向：确保 start 在 'lower' 端，end 在 'upper' 端
    标准：按主方向排序（通常是 x 轴，也可用 PCA 第一主轴）
    """
    N = start.shape[0]
    
    # 计算每条纤维的主方向向量
    seg_vec = end - start  # [N,3]
    

    
    # 按主成分方向（更通用）
    from sklearn.decomposition import PCA
    pca = PCA(n_components=1, random_state=42)
    main_axis = pca.fit(seg_vec).components_[0]  # [3,]
    projection = np.dot(seg_vec, main_axis)  # [N,]
    flip_mask = projection < 0
    
    # 执行翻转
    start_norm = np.where(flip_mask[:, None], end, start)
    end_norm = np.where(flip_mask[:, None], start, end)
    
    # 对应翻转四分位点（q1 <-> q3）
    q1_norm = np.where(flip_mask[:, None], q3, q1)
    q3_norm = np.where(flip_mask[:, None], q1, q3)
    
    # mid 不变（始终是中点）
    mid_norm = mid
    
    return start_norm, end_norm, mid_norm, q1_norm, q3_norm



def extract_and_process_data(mat_file_path, output_csv_path,
                             space_weight=6.0,
                             dc_pos_weight=2.5,         # DC位置权重
                             orientation_weight=1.7,    # 主方向
                             qpoint_weight=6.0,         # q1/q3点权重
                             start_end_weight=8.0,      # 起点终点权重
                             mid_weight=0.5,            # 中点权重
                             span_weight=1.5,           # 空间跨度
                             curliness_weight=3.7):          
    """
    V3: 
      - 去掉：弧长、卷曲度、弯曲度、PCA投影
      - 保留：DC位置、质心、方向、跨度、起点、终点、中点、q1/q3点
      - 权重调整：保持原有的几何点权重配置
    """
    with h5py.File(mat_file_path, 'r') as mat:
        all_betas_x = mat['current_betas_x'][()]
        all_betas_y = mat['current_betas_y'][()]
        all_betas_z = mat['current_betas_z'][()]

        def clean_coeffs(arr):
            arr = np.asarray(arr, dtype=np.float64).T
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            return arr

        all_betas_x = clean_coeffs(all_betas_x)
        all_betas_y = clean_coeffs(all_betas_y)
        all_betas_z = clean_coeffs(all_betas_z)

        beta_x_even = all_betas_x[:, :9]
        beta_y_even = all_betas_y[:, :9]
        beta_z_even = all_betas_z[:, :9]

        # 频谱
        sq_sum = beta_x_even[:,1:]**2 + beta_y_even[:,1:]**2 + beta_z_even[:,1:]**2  
        sq_sum = np.maximum(sq_sum, 0.0)
        mags = np.sqrt(sq_sum)
        mag_sum = mags.sum(axis=1, keepdims=True) + 1e-12
        mags_norm = mags / mag_sum
        n = np.arange(1,9)
        mags_weighted = mags_norm * (1.0 / (n**2))
        mags_cum = np.cumsum(mags_norm, axis=1)

        # DC 位置
        pos_feats = np.stack([beta_x_even[:,0], beta_y_even[:,0], beta_z_even[:,0]], axis=1)

        # 几何特征 ---
        # 采样点: 0, 0.25, 0.5, 0.75, 1.0 用于几何特征
        ts_geom = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        
        k_idx = np.arange(beta_x_even.shape[1], dtype=np.float64)
        cos_tbl_full = np.cos(np.pi * np.outer(ts_geom, k_idx))

        def recon(beta_mat):
            return (cos_tbl_full @ beta_mat.T).T

        x_all = recon(beta_x_even)
        y_all = recon(beta_y_even)
        z_all = recon(beta_z_even)
        
        # [N, 3, T]
        points_all = np.stack([x_all, y_all, z_all], axis=1)

        # --- 提取几何关键点 ---
        t_index = {t: i for i, t in enumerate(ts_geom)}
        start_xyz = points_all[:, :, t_index[0.0]]
        mid_xyz   = points_all[:, :, t_index[0.5]]
        end_xyz   = points_all[:, :, t_index[1.0]]
        q1_xyz    = points_all[:, :, t_index[0.25]]
        q3_xyz    = points_all[:, :, t_index[0.75]]

        # 标准化方向 (使用原来的函数)
        start_xyz, end_xyz, mid_xyz, q1_xyz, q3_xyz = normalize_fiber_direction(
            start_xyz, end_xyz, mid_xyz, q1_xyz, q3_xyz
        )

        # --- NEW: 计算卷曲度 (Curliness) ---
        vec_start_mid = mid_xyz - start_xyz
        vec_mid_end = end_xyz - mid_xyz
        norm_sm = np.linalg.norm(vec_start_mid, axis=1, keepdims=True) + 1e-12
        norm_me = np.linalg.norm(vec_mid_end, axis=1, keepdims=True) + 1e-12
        
        # (a . b) / (|a|*|b|)
        cos_angle = np.sum(vec_start_mid * vec_mid_end, axis=1, keepdims=True) / (norm_sm * norm_me)
        curliness = cos_angle # [N, 1], -1 for straight, +1 for U-turn
        
        # --- 基本几何特征 ---
        centroid_xyz = (start_xyz + mid_xyz + end_xyz) / 3.0
        seg_vec = end_xyz - start_xyz
        seg_len = np.linalg.norm(seg_vec, axis=1, keepdims=True) + 1e-12 # 弦长
        seg_unit = seg_vec / seg_len
        orientation = seg_unit

        # 轴向跨度 (基于5个关键点)
        stack_sample = np.stack([start_xyz, mid_xyz, end_xyz, q1_xyz, q3_xyz], axis=2)
        xyz_min = stack_sample.min(axis=2)
        xyz_max = stack_sample.max(axis=2)
        span_xyz = xyz_max - xyz_min

        # --- 重新组织空间特征块 ---
        space_block = np.concatenate([
            pos_feats,       # 3  DC位置 (权重2.0)
            centroid_xyz,    # 3  质心位置 (权重0.5)
            orientation,     # 3  主方向 (权重1.0)
            span_xyz,        # 3  空间跨度 (权重3.0)
            start_xyz,       # 3  起点 (权重4.0)
            end_xyz,         # 3  终点 (权重4.0)
            mid_xyz,         # 3  中点 (权重1.0)
            q1_xyz,          # 3  1/4点 (权重4.0)
            q3_xyz,           # 3  3/4点 (权重4.0)
            curliness        # 1 (NEW: 卷曲度)
        ], axis=1)        # 总 27

        # --- 汇总与加权 ---
        all_features_raw = np.concatenate([
            mags_weighted,   # 8
            mags_cum,        # 8
            space_block      # 28
        ], axis=1)           # 8+8+28 = 44

        scaler = StandardScaler()
        feats_std = scaler.fit_transform(all_features_raw)

        FREQ_DIM = 16
        SPACE_DIM = space_block.shape[1]
        IDX_SPACE = slice(FREQ_DIM, FREQ_DIM + SPACE_DIM)
        
        SPACE_OFFSETS = {
            'dc': (0,3), 'centroid': (3,6), 'orientation': (6,9), 'span': (9,12),
            'start': (12,15), 'end': (15,18), 'mid': (18,21), 'q1': (21,24), 'q3': (24,27), 'curliness': (27,28)
        }

        feats_std[:, IDX_SPACE] *= space_weight

        def w(name, factor):
            if name not in SPACE_OFFSETS: return
            a,b = SPACE_OFFSETS[name]
            feats_std[:, FREQ_DIM + a:FREQ_DIM + b] *= factor

        w('dc', dc_pos_weight)
        w('centroid', mid_weight)
        w('orientation', orientation_weight)
        w('span', span_weight)
        w('start', start_end_weight)
        w('end', start_end_weight)
        w('mid', mid_weight)
        w('q1', qpoint_weight)
        w('q3', qpoint_weight)
        w('curliness', curliness_weight)

        if np.isnan(feats_std).any() or np.isinf(feats_std).any():
            print("警告：特征出现 NaN/Inf -> 0")
            feats_std = np.nan_to_num(feats_std, nan=0.0, posinf=0.0, neginf=0.0)

        df_features = pd.DataFrame(feats_std)
        df_features.to_csv(output_csv_path, index=False)
        print(f"特征已保存: {output_csv_path} | 总特征维度={feats_std.shape[1]}")

        # 读取 labels 和 betas 
        def read_matlab_labels(mat_file, key='current_labels', N=None):
            try:
                ds = mat_file[key]
                if ds.dtype.kind == 'O' or (ds.shape and isinstance(ds[0,0], h5py.Reference)):
                    refs = ds[0,:] if ds.shape[0]==1 else ds[:,0]
                    labels=[]
                    for ref in refs:
                        try:
                            arr = mat_file[ref][()]
                            arr = np.asarray(arr).squeeze()
                            if arr.dtype.kind in ('S',):
                                s = b''.join(arr.flatten().tolist()).decode('utf-8','ignore')
                            elif arr.dtype.kind in ('U',):
                                s = ''.join(arr.flatten().tolist())
                            elif np.issubdtype(arr.dtype, np.integer):
                                s = ''.join(chr(int(c)) for c in arr.flatten())
                            else:
                                s = str(arr)
                            labels.append(s)
                        except Exception:
                            labels.append('')
                    return np.array(labels, dtype=object)
                else:
                    arr = ds[()]
                    if arr.dtype.kind == 'S':
                        return np.array([x.decode('utf-8','ignore') for x in arr.flatten()], dtype=object)
                    elif arr.dtype.kind == 'U':
                        return arr.flatten().astype(object)
                    else:
                        return arr.astype(str).flatten().astype(object)
            except Exception as e:
                print(f"读取 '{key}' 失败: {e}")
                return None if N is None else np.array([f'idx_{i}' for i in range(N)], dtype=object)

        labels_array = read_matlab_labels(mat, 'current_labels', N=all_betas_x.shape[0])
        N = all_betas_x.shape[0]
        if labels_array is None or len(labels_array)!=N:
            print(f"警告：labels 数量不匹配，已对齐/填充")
            if labels_array is None:
                labels_array = np.array([f'idx_{i}' for i in range(N)], dtype=object)
            elif len(labels_array) > N:
                labels_array = labels_array[:N]
            else:
                pad = np.array([f'idx_{i}' for i in range(len(labels_array),N)], dtype=object)
                labels_array = np.concatenate([labels_array,pad])

        betas_features = np.concatenate((all_betas_x, all_betas_y, all_betas_z), axis=1)

        return {
            'current_betas_x': all_betas_x,
            'current_betas_y': all_betas_y,
            'current_betas_z': all_betas_z,
            'current_labels': labels_array
        }, df_features, betas_features


class _SphericalKMeans:
    def __init__(self, n_clusters, max_iter=100, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.labels_ = None
        self.cluster_centers_ = None
        self.inertia_ = None
        self.method = "spherical-kmeans"

    def fit(self, X_unit):
        # X_unit 已归一化 (N,d)
        rng = np.random.default_rng(self.random_state)
        N = X_unit.shape[0]
        # 随机无放回初始化
        init_idx = rng.choice(N, size=self.n_clusters, replace=False)
        centers = X_unit[init_idx].copy()

        prev_labels = None
        for it in range(self.max_iter):
            # 分配
            sims = X_unit @ centers.T  # (N,k)
            labels = np.argmax(sims, axis=1)

            if prev_labels is not None:
                changed = np.mean(labels != prev_labels)
                if changed < self.tol:
                    break
            prev_labels = labels

            # 更新
            for k in range(self.n_clusters):
                mask = (labels == k)
                if not np.any(mask):
                    # 重新采样一个点作为中心
                    ridx = rng.integers(0, N)
                    centers[k] = X_unit[ridx]
                    continue
                c = X_unit[mask].sum(axis=0)
                nrm = np.linalg.norm(c) + 1e-12
                centers[k] = c / nrm

        # 计算惯性: Σ (1 - cos)
        sims_final = np.sum(X_unit * centers[labels], axis=1)
        inertia = float(np.sum(1.0 - sims_final))

        self.labels_ = labels
        self.cluster_centers_ = centers
        self.inertia_ = inertia
        return self

import numpy as np

class MiniBatchSphericalKMeans:
    def __init__(self, n_clusters, batch_size=1024, max_iter=100, tol=1e-4,
                 random_state=42, init='kmeans++'):
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = np.random.default_rng(random_state)
        self.init = init
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def _normalize(self, X):
        norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / norm

    def _init_centers(self, X):
        n, d = X.shape
        rng = self.random_state
        centers = np.empty((self.n_clusters, d), dtype=X.dtype)
        if self.init == 'random':
            idx = rng.choice(n, self.n_clusters, replace=False)
            centers = X[idx].copy()
        elif self.init == 'kmeans++':
            idx = rng.integers(0, n)
            centers[0] = X[idx]
            closest_dist = np.full(n, np.inf, dtype=np.float32)
            for i in range(1, self.n_clusters):
                sims = X @ centers[i-1].T
                sims = np.clip(sims, -1.0, 1.0)
                dist = 1.0 - sims
                dist = np.maximum(dist, 0.0)
                # 维护到最近中心的距离
                closest_dist = np.minimum(closest_dist, dist)
                # 若全部为0（重复点），随机挑选
                total = closest_dist.sum()
                if not np.isfinite(total) or total <= 1e-12:
                    idx = rng.integers(0, n)
                else:
                    probs = closest_dist / total
                    # 保障数值非负且归一
                    probs = np.clip(probs, 0.0, None)
                    s = probs.sum()
                    if s <= 0:
                        probs = np.full(n, 1.0 / n)
                    else:
                        probs /= s
                    idx = rng.choice(n, p=probs)
                centers[i] = X[idx]
        else:
            raise ValueError("init must be 'random' or 'kmeans++'")
        return self._normalize(centers)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        X = self._normalize(X)
        n, d = X.shape
        rng = self.random_state

        # 初始化中心
        centers = self._init_centers(X)

        prev_inertia = None
        for it in range(self.max_iter):
            # mini-batch 随机采样
            idx = rng.choice(n, size=min(self.batch_size, n), replace=False)
            batch = X[idx]

            # 分配
            sims = batch @ centers.T
            labels = np.argmax(sims, axis=1)

            # 更新（在线更新中心）
            for k in range(self.n_clusters):
                mask = (labels == k)
                if not np.any(mask):
                    continue
                c = batch[mask].sum(axis=0)
                c = c / (np.linalg.norm(c) + 1e-12)
                # 使用动量更新（平滑收敛）
                centers[k] = 0.9 * centers[k] + 0.1 * c
                centers[k] /= (np.linalg.norm(centers[k]) + 1e-12)

            # 惯性估计
            sims_full = np.sum(X * centers[np.argmax(X @ centers.T, axis=1)], axis=1)
            inertia = float(np.sum(1.0 - sims_full))

            if prev_inertia is not None:
                rel_improve = (prev_inertia - inertia) / (prev_inertia + 1e-12)
                if rel_improve < self.tol:
                    break
            prev_inertia = inertia

        # 最终结果
        labels_full = np.argmax(X @ centers.T, axis=1)
        self.cluster_centers_ = centers
        self.labels_ = labels_full
        self.inertia_ = inertia
        return self



def find_optimal_clusters_kmedoids_cosine(data, n_clusters_range, dir_path, 
                                          ratio_target=0.75, min_gain=0.02,
                                          large_n_threshold=50000):
    """
   Spherical KMeans，避免 KMedoids 的 n^2 内存问题。
    """
    X = np.asarray(data, dtype=np.float32)
    n, d = X.shape
    X_norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X_sphere = X / X_norm

    ks = list(n_clusters_range)
    max_clusters = min(max(ks), n)
    if max_clusters < max(ks):
        print(f"警告：样本数 {n} < 最大聚类数 {max(ks)}，截断为 {max_clusters}")
        ks = list(range(min(ks), max_clusters + 1))

    models = []
    inertia_list = []

    for k in ks:
        # model = _SphericalKMeans(n_clusters=k, max_iter=1000, tol=1e-5, random_state=42).fit(X_sphere)
        model = MiniBatchSphericalKMeans(n_clusters=k, batch_size=2048, max_iter=1000, tol=1e-5,
                                         random_state=42, init='kmeans++').fit(X_sphere)
        models.append(model)
        inertia_list.append(model.inertia_)

    inertia = np.array(inertia_list, dtype=float)
    if inertia.size == 0:
        raise RuntimeError("inertia 为空，检查输入数据或 k 范围。")

    base = inertia[0]
    span = max(base - inertia.min(), 1e-12)
    explained = (base - inertia) / span

    criterion = ""
    cand_idx = np.where(explained >= ratio_target)[0]
    if len(cand_idx) > 0:
        elbow_idx = int(cand_idx[0])
        criterion = f"explained>=target({ratio_target:.2f})"
    else:
        gain = np.zeros_like(inertia)
        gain[1:] = (inertia[:-1] - inertia[1:]) / span
        low_gain = np.where(gain[1:] < min_gain)[0] + 1
        if len(low_gain) > 0:
            elbow_idx = int(low_gain[0])
            criterion = f"marginal_gain<min_gain({min_gain:.2f})"
        else:
            try:
                x = np.array(ks, dtype=float)
                x_n = (x - x.min()) / (x.max() - x.min() + 1e-12)
                y_n = (inertia - inertia.min()) / (inertia.max() - inertia.min() + 1e-12)
                kl = KneeLocator(x_n, y_n, curve='convex', direction='decreasing', S=1.0)
                if kl.knee is not None:
                    elbow_idx = int(np.argmin(np.abs(x_n - kl.knee)))
                    criterion = "knee_locator"
                else:
                    elbow_idx = max(0, len(ks)//2 - 1)
                    criterion = "fallback_mid"
            except Exception:
                elbow_idx = max(0, len(ks)//2 - 1)
                criterion = "exception_fallback"
    elbow_idx = max(0, min(elbow_idx, len(ks) - 1))
    best_k = ks[elbow_idx]
    best_model = models[elbow_idx]

    print(f"最佳聚类数: {best_k} | 方法: spherical-kmeans | 解释度: {explained[elbow_idx]:.3f} | 判据: {criterion}")

    # 可视化
    plt.figure(figsize=(14, 9))
    plt.subplot(2, 2, 1)
    plt.plot(ks, inertia, 'bo-')
    plt.xlabel('k'); plt.ylabel('Sum(1-cos)'); plt.title('Elbow (Spherical KMeans)')
    plt.axvline(best_k, color='r', ls='--')

    plt.subplot(2, 2, 2)
    fd = np.gradient(inertia)
    plt.plot(ks, fd, 'go-')
    plt.xlabel('k'); plt.ylabel('First Derivative'); plt.title('First Derivative')
    plt.axvline(best_k, color='r', ls='--')

    plt.subplot(2, 2, 3)
    plt.plot(ks, explained, 'mo-')
    plt.xlabel('k'); plt.ylabel('Explained'); plt.title(f'Explained (target={ratio_target:.0%})')
    plt.axhline(ratio_target, color='k', ls='--')
    plt.axvline(best_k, color='r', ls='--')

    plt.subplot(2, 2, 4)
    gain_plot = np.zeros_like(inertia); gain_plot[1:] = (inertia[:-1] - inertia[1:]) / (base + 1e-12)
    plt.plot(ks, gain_plot, 'co-')
    plt.xlabel('k'); plt.ylabel('Marginal Gain (vs base)')
    plt.title(f'Marginal Gain (th={min_gain:.0%})')
    plt.axhline(min_gain, color='k', ls='--')
    plt.axvline(best_k, color='r', ls='--')

    plt.tight_layout()
    plt.savefig(os.path.join(dir_path, 'cluster_analysis.png'))
    plt.close()

    # 保存 meta
    meta = {
        "ks": ks,
        "inertia": inertia_list,
        "explained": explained.tolist(),
        "best_k": best_k,
        "criterion": criterion,
        "ratio_target": ratio_target,
        "min_gain": min_gain
    }
    with open(os.path.join(dir_path, 'cluster_analysis_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return best_k, best_model




def find_optimal_clusters(data, n_clusters_range, dir_path):
    inertia_list = []
    km_models = []
    metrics_list = []


    # 确保n_clusters_range不超过数据点数量
    max_clusters = min(max(n_clusters_range), data.shape[0])


    for n in n_clusters_range:
        kmean = KMeans(
            n_clusters=n,
            init='k-means++',  # 更智能的初始化
            n_init=15,         # 增加初始化次数
            max_iter=10000,    # 确保收敛
            tol=1e-5,          # 提高精度
            algorithm='lloyd', 
            random_state=42    # 固定随机种子以便复现
        )
        kmean.fit(data)
        km_models.append(kmean)
        inertia_list.append(kmean.inertia_)
        evaluator = EvaluationMetrics()
        evaluator.compute_metrics(data, kmean.labels_)
        metrics_list.append({
            'k': n,
            'silhouette': evaluator.silhouette,
            'calinski_harabasz': evaluator.calinski_harabasz,
            'davies_bouldin': evaluator.davies_bouldin,
        })

    # 使用惯性值计算斜率变化
    inertia_array = np.array(inertia_list)
    
    # 使用Savitzky-Golay滤波平滑曲线
    if len(n_clusters_range) > 5:
        window_length = min(5, len(n_clusters_range) - 2)
        if window_length % 2 == 0:
            window_length += 1  # 窗口长度必须是奇数
        smoothed = savgol_filter(inertia_array, window_length, 2)
        first_derivative = np.gradient(smoothed)  # 计算一阶导数
    else:
        first_derivative = np.gradient(inertia_array)  # 直接计算一阶导数
    
    # 计算二阶导数
    second_derivative = np.gradient(first_derivative)
    
    # 寻找一阶导数已经变得缓和的点，找到二阶导数接近0且保持稳定的区域的开始点
    if len(second_derivative) > 3:
        # 计算二阶导数的移动平均，判断其稳定性
        window_size = min(3, len(second_derivative) - 1)
        stability = np.array([np.std(second_derivative[i:i+window_size]) 
                             for i in range(len(second_derivative) - window_size + 1)])
        
        # 避开序列开头，从第二个点开始找
        threshold = np.mean(np.abs(second_derivative)) * 0.4  # 阈值设为平均值的30%
        stable_points = np.where((stability[1:] < threshold) & 
                                (np.abs(second_derivative[1:-window_size+1]) < threshold))[0] + 1
        
        if len(stable_points) > 0:
            elbow_point_idx = stable_points[0]  # 第一个满足条件的点
        else:
            # 如果没有满足稳定条件的点, 选择二阶导数标准差最小的点
            elbow_point_idx = np.argmin(stability)
    else:
        # 数据点太少，选择中间点
        elbow_point_idx = len(n_clusters_range) // 2
    
    # 确保索引在有效范围内
    elbow_point_idx = max(0, min(elbow_point_idx, len(n_clusters_range) - 1))
    
    # 选择最佳的聚类数
    best_k = n_clusters_range[elbow_point_idx]
    best_model = km_models[elbow_point_idx]
    
    print(f"最佳聚类数: {best_k}")


    # 创建一个2x3的图形布局，增加一个子图展示二阶导数
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.plot(n_clusters_range, inertia_list, 'bo-')
    plt.xlabel('Number of clusters')
    plt.ylabel('Inertia (SSE)')
    plt.title('Elbow Method')
    plt.axvline(x=best_k, color='r', linestyle='--')
    
    plt.subplot(2, 3, 2)
    plt.plot(n_clusters_range, first_derivative, 'go-')
    plt.xlabel('Number of clusters')
    plt.ylabel('First Derivative')
    plt.title('First Derivative of Inertia')
    plt.axvline(x=best_k, color='r', linestyle='--')
    
    
    plt.subplot(2, 3, 4)
    plt.plot([m['k'] for m in metrics_list], [m['silhouette'] for m in metrics_list], 'go-')
    plt.xlabel('Number of clusters')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    plt.axvline(x=best_k, color='r', linestyle='--')

    plt.subplot(2, 3, 5)
    plt.plot([m['k'] for m in metrics_list], [m['calinski_harabasz'] for m in metrics_list], 'mo-')
    plt.xlabel('Number of clusters')
    plt.ylabel('Calinski-Harabasz Score')
    plt.title('CH Score Analysis')
    plt.axvline(x=best_k, color='r', linestyle='--')

    plt.subplot(2, 3, 6)
    plt.plot([m['k'] for m in metrics_list], [m['davies_bouldin'] for m in metrics_list], 'co-')
    plt.xlabel('Number of clusters')
    plt.ylabel('Davies-Bouldin Score')
    plt.title('DB Score Analysis')
    plt.axvline(x=best_k, color='r', linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(dir_path, 'cluster_analysis.png'))
    print(f"聚类分析图已保存到: {os.path.join(dir_path, 'cluster_analysis.png')}")
    plt.close()

    return best_k, best_model

def kmedoids_cosine_cluster(data_std, n_clusters, random_state=42):
    """
    用 KMedoids + 余弦距离进行聚类。
    data_std: 已标准化的特征（你的 df_features）
    返回 (model, data_cos)
    """
    # 对余弦距离，先做 L2 归一化
    data_cos = normalize(data_std, norm='l2')
    model = KMedoids(
        n_clusters=n_clusters,
        metric='cosine',
        init='k-medoids++',
        method='pam',
        max_iter=1000,
        random_state=random_state
    )
    model.fit(data_cos)
    return model, data_cos

def process_one_mat(mat_file_path):
    """并行处理时，每个mat文件的主要逻辑。"""
    
    dir_path = os.path.dirname(mat_file_path)
    output_csv_path = os.path.join(dir_path, 'all_betas_features.csv')
    labels_output_path = os.path.join(dir_path, 'labels.csv')
    all_labels_features_path = os.path.join(dir_path, 'all_labels_features.csv')
    labels_features_path = os.path.join(dir_path, 'labels_features.csv')

    print(f"处理目录: {dir_path}")
    mat, df_features, betas_features = extract_and_process_data(mat_file_path, output_csv_path)

    data = df_features.values
    mat_labels = mat['current_labels'].flatten()
    n_clusters_range = range(5, 15)

    use_kmedoids_for_elbow = True 
    if use_kmedoids_for_elbow:
        best_k, best_model = find_optimal_clusters_kmedoids_cosine(data, n_clusters_range, dir_path)
        labels = best_model.labels_
    else:
        best_k, best_model = find_optimal_clusters(data, n_clusters_range, dir_path)
        labels = best_model.predict(data)

    # output_data = pd.DataFrame({'MATLAB_Label': mat_labels, 'Cluster_Label': labels})
    mat_labels_split = [str(label).split('_') for label in mat_labels]
    # print(mat_labels_split)
    matlab_labels = [split_label[1] if len(split_label) > 1 else split_label[0] for split_label in mat_labels_split]
    # [split_label[1] + '_' + split_label[2] if len(split_label) > 2 else split_label[1] for split_label in mat_labels_split]
    # print(matlab_labels)
    output_data = pd.DataFrame({'MATLAB_Label': matlab_labels, 'Cluster_Label': labels})
    output_data.to_csv(labels_output_path, index=False)

    labels_df = pd.DataFrame({'label': labels})
    betas_features_df = pd.DataFrame(betas_features)
    merged_df = pd.concat([labels_df, betas_features_df], axis=1)
    sorted_df = merged_df.sort_values(by=['label'])
    sorted_df.to_csv(all_labels_features_path, index=False)

    merged_df = pd.concat([labels_df, df_features], axis=1)
    sorted_df = merged_df
    sorted_df.to_csv(labels_features_path, index=False)

    print(f"完成处理: {mat_file_path}")
    print(f"保存结果到: {dir_path}")
    print("-------------------")
    # except Exception as e:
    #     print(f"处理 {mat_file_path} 时出错: {str(e)}")




if __name__ == "__main__":
    base_dir = '/data/mzx/Results2/clusters'

    # 收集所有子目录下的 mat 文件
    all_mat_files = []
    for subdir in os.listdir(base_dir):
        subdir_path = os.path.join(base_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        mat_files = glob.glob(os.path.join(subdir_path, '*.mat'))
        all_mat_files.extend(mat_files)

    print(f"共发现 {len(all_mat_files)} 个mat文件，开始并行处理...")

    # 串行处理
    # for mat_file in all_mat_files:
    #     process_one_mat(mat_file)

    # 并行处理（受内存门控，最多4进程，逐个创建）
    import multiprocessing as mp
    ctx = mp.get_context("spawn")  # 更稳妥的启动方式

    MAX_PROCS = 56
    MEM_THRESHOLD_GB = 50.0
    CHECK_INTERVAL = 5  # 秒

    def _avail_mem_gb():
        try:
            import psutil
            return psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            # fallback: /proc/meminfo
            try:
                with open('/proc/meminfo', 'r') as f:
                    for line in f:
                        if line.startswith('MemAvailable:'):
                            kb = int(line.split()[1])
                            return kb / (1024 ** 2)
            except Exception:
                return 0.0

    pending = list(all_mat_files)
    active = []

    while pending or active:
        # 清理已结束的进程
        still_alive = []
        for p in active:
            if p.is_alive():
                still_alive.append(p)
            else:
                p.join()
        active = still_alive

        # 若可创建新进程则检查内存并创建
        if pending and len(active) < MAX_PROCS:
            avail = _avail_mem_gb()
            if avail > MEM_THRESHOLD_GB:
                mat_path = pending.pop(0)
                p = ctx.Process(target=process_one_mat, args=(mat_path,))
                p.daemon = False
                p.start()
                active.append(p)
                print(f"已启动进程: {mat_path} | 可用内存: {avail:.1f} GB | 活动进程: {len(active)}/{MAX_PROCS}")
                # 创建完一个进程后等待10秒，再继续检查内存
                time.sleep(CHECK_INTERVAL)
                continue
            else:
                print(f"可用内存不足：{avail:.1f} GB < {MEM_THRESHOLD_GB:.1f} GB，等待 {CHECK_INTERVAL}s 后重试...")
                time.sleep(CHECK_INTERVAL)
                continue
        # 没有可创建但仍有活动进程，短暂等待
        if active:
            time.sleep(1)

    print("所有文件处理完成")

