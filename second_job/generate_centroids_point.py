import os
import pandas as pd
import numpy as np
from dipy.io.streamline import load_trk, save_trk
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.segment.clustering import QuickBundles
from dipy.tracking.streamline import Streamlines
from dipy.io.stateful_tractogram import Origin
from dipy.segment.featurespeed import ResampleFeature
from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric, MinimumAverageDirectFlipMetric
from dipy.tracking.streamline import length, set_number_of_points
from scipy.io import savemat
from scipy.interpolate import UnivariateSpline, splprep, splev
from scipy.ndimage import gaussian_filter1d


# ========== 方向对齐增强配置与工具 ==========
ENFORCE_AXIS = None  # 可设为 '+z' 等；不需要则保持 None
_DECISION_CFG = {
    'resample_points': 32,
    'frechet_weight': 0.35,
    'avg_dist_weight': 0.35,
    'endpoint_weight': 0.20,
    'dot_weight': 0.10,
    'ambiguous_margin': 0.05,
    'min_direction_norm': 1e-3
}


def _resample(sl, n):
    try:
        return set_number_of_points([sl], n)[0]
    except Exception:
        return sl

def _avg_point_dist(a, b):
    return np.mean(np.linalg.norm(a - b, axis=1))

def _discrete_frechet(P, Q):
    n, m = len(P), len(Q)
    ca = np.full((n, m), -1.0)
    def d(i, j): return np.linalg.norm(P[i] - Q[j])
    def rec(i, j):
        if ca[i, j] >= 0: return ca[i, j]
        if i == 0 and j == 0:
            ca[i, j] = d(0, 0)
        elif i == 0:
            ca[i, j] = max(rec(0, j - 1), d(0, j))
        elif j == 0:
            ca[i, j] = max(rec(i - 1, 0), d(i, 0))
        else:
            ca[i, j] = max(min(rec(i - 1, j), rec(i - 1, j - 1), rec(i, j - 1)), d(i, j))
        return ca[i, j]
    return rec(n - 1, m - 1)

def _orientation_decide(ref, cand, cfg):
    n_res = cfg['resample_points']
    ref_r = _resample(ref, n_res)
    fwd = _resample(cand, n_res)
    bwd = fwd[::-1]

    ref_v = ref_r[-1] - ref_r[0]
    cand_v = fwd[-1] - fwd[0]
    nr = np.linalg.norm(ref_v); nc = np.linalg.norm(cand_v)
    if nr < cfg['min_direction_norm'] or nc < cfg['min_direction_norm']:
        return False, 0.0, {'short': True}

    ref_u = ref_v / nr
    fwd_u = cand_v / nc
    bwd_u = -fwd_u

    dot_f = np.dot(ref_u, fwd_u)
    dot_b = np.dot(ref_u, bwd_u)

    ep_f = np.linalg.norm(fwd[0]-ref_r[0]) + np.linalg.norm(fwd[-1]-ref_r[-1])
    ep_b = np.linalg.norm(bwd[0]-ref_r[0]) + np.linalg.norm(bwd[-1]-ref_r[-1])

    apd_f = _avg_point_dist(ref_r, fwd)
    apd_b = _avg_point_dist(ref_r, bwd)

    try:
        fre_f = _discrete_frechet(ref_r, fwd)
        fre_b = _discrete_frechet(ref_r, bwd)
    except Exception:
        fre_f, fre_b = apd_f, apd_b

    eps = 1e-8
    adv_apd = (apd_b - apd_f) / (apd_b + apd_f + eps)
    adv_fre = (fre_b - fre_f) / (fre_b + fre_f + eps)
    adv_ep  = (ep_b  - ep_f ) / (ep_b  + ep_f  + eps)
    adv_dot = (dot_f - dot_b) * 0.5  # ~dot_f

    score = (
        cfg['avg_dist_weight'] * adv_apd +
        cfg['frechet_weight'] * adv_fre +
        cfg['endpoint_weight'] * adv_ep +
        cfg['dot_weight'] * adv_dot
    )
    flip = score < 0
    info = {
        'score': float(score),
        'ambiguous': abs(score) < cfg['ambiguous_margin'],
        'dot_f': float(dot_f),
        'dot_b': float(dot_b)
    }
    return flip, score, info

def _kmeans2(points, max_iter=30):
    pts = np.asarray(points)
    if len(pts) < 2:
        return np.zeros(len(pts), dtype=int), pts
    c0 = pts[0]
    d = np.linalg.norm(pts - c0, axis=1)
    c1 = pts[np.argmax(d)]
    centers = np.stack([c0, c1])
    labels = np.zeros(len(pts), dtype=int)
    for _ in range(max_iter):
        dist = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dist, axis=1)
        if np.all(new_labels == labels):
            break
        labels = new_labels
        for k in (0,1):
            sel = pts[labels==k]
            if len(sel)>0:
                centers[k] = sel.mean(axis=0)
    return labels, centers

def _spectral_signs(vectors):
    V = np.vstack(vectors)
    G = V @ V.T
    try:
        w, eigv = np.linalg.eigh(G)
        principal = eigv[:, -1]
        s = np.sign(principal)
        s[s==0] = 1
    except Exception:
        meanv = V.mean(axis=0)
        if np.linalg.norm(meanv) < 1e-8:
            s = np.ones(len(V))
        else:
            s = np.sign(V @ meanv)
            s[s==0] = 1
    return s

def _apply_enforce_axis(streamlines, enforce_axis):
    if not enforce_axis:
        return streamlines
    axis = enforce_axis.replace('+','').replace('-','')
    desired = 1 if enforce_axis.startswith('+') or enforce_axis[-1] in 'xyz' else -1
    idx = {'x':0,'y':1,'z':2}[axis]
    dirs = []
    for sl in streamlines:
        v = sl[-1]-sl[0]
        n = np.linalg.norm(v)
        dirs.append(v/n if n>1e-8 else np.zeros(3))
    gv = np.mean(dirs, axis=0)
    if np.linalg.norm(gv)>1e-8 and np.sign(gv[idx]) != desired:
        return [sl[::-1] for sl in streamlines]
    return streamlines

def _group_unify(streamlines):
    if len(streamlines) <= 1:
        return streamlines
    # 谱方向
    dirs = []
    for sl in streamlines:
        v = sl[-1]-sl[0]; n = np.linalg.norm(v)
        dirs.append(v/n if n>1e-8 else np.zeros(3))
    signs = _spectral_signs(dirs)
    spec_aligned = [sl if signs[i]>0 else sl[::-1] for i, sl in enumerate(streamlines)]
    # 端点聚类
    starts = np.array([sl[0] for sl in spec_aligned])
    ends   = np.array([sl[-1] for sl in spec_aligned])
    all_pts = np.vstack([starts, ends])
    lbl, centers = _kmeans2(all_pts)
    lbl_starts = lbl[:len(spec_aligned)]
    counts = np.bincount(lbl_starts, minlength=2)
    start_cluster = np.argmax(counts)
    final = []
    for i, sl in enumerate(spec_aligned):
        if lbl_starts[i] != start_cluster:
            final.append(sl[::-1])
        else:
            final.append(sl)
    # 解剖轴约束
    final = _apply_enforce_axis(final, ENFORCE_AXIS)
    return final

def align_streamline_direction(reference, streamlines):
    """
    方向对齐:
    1) 相对参考流线逐条判决
    2) 组层级谱+端点聚类统一
    3) 可选 ENFORCE_AXIS 约束
    """
    ref = np.asarray(reference)
    out = []
    for i, sl in enumerate(streamlines):
        sl_arr = np.asarray(sl)
        if i == 0 and np.allclose(sl_arr, ref):
            out.append(sl_arr)
            continue
        flip, score, info = _orientation_decide(ref, sl_arr, _DECISION_CFG)
        if info.get('ambiguous'):
            print(f"[AMB] streamline {i} score={info['score']:.4f} dot_f={info['dot_f']:.3f}")
        out.append(sl_arr[::-1] if flip else sl_arr)
    # 组统一
    out = _group_unify(out)
    return Streamlines(out)


def smooth_streamline(streamline, method='bspline', smoothing_factor=None, sigma=1.0):
    """
    对流线进行平滑处理
    
    参数:
        streamline: 流线数据 [n_points, 3]
        method: 平滑方法 ('bspline', 'gaussian', 'moving_average', 'combined')
        smoothing_factor: B样条平滑因子，None为自动
        sigma: 高斯平滑的标准差
    
    返回:
        smoothed_streamline: 平滑后的流线
    """
    if len(streamline) < 4:
        return streamline
    
    streamline = np.array(streamline)
    
    if method == 'bspline':
        return bspline_smooth(streamline, smoothing_factor)
    elif method == 'gaussian':
        return gaussian_smooth(streamline, sigma)
    elif method == 'moving_average':
        return moving_average_smooth(streamline)
    elif method == 'combined':
        # 先用B样条，再用轻微的高斯平滑
        smoothed = bspline_smooth(streamline, smoothing_factor)
        return gaussian_smooth(smoothed, sigma=0.5)
    else:
        return streamline

def bspline_smooth(streamline, smoothing_factor=None):
    """使用B样条进行平滑"""
    try:
        streamline = np.array(streamline)
        n_points = len(streamline)
        
        if n_points < 4:
            return streamline
        
        # 参数化：使用累积弧长
        distances = np.cumsum(np.sqrt(np.sum(np.diff(streamline, axis=0)**2, axis=1)))
        distances = np.insert(distances, 0, 0)  # 在开头插入0
        
        # 归一化到[0,1]
        if distances[-1] > 0:
            u = distances / distances[-1]
        else:
            u = np.linspace(0, 1, n_points)
        
        # 自动设置平滑因子
        if smoothing_factor is None:
            # 根据点数和流线长度自动调整
            streamline_length = distances[-1]
            smoothing_factor = min(n_points * 0.1, streamline_length * 0.01)
        
        # 对每个维度进行B样条拟合
        smoothed_streamline = np.zeros_like(streamline)
        
        for dim in range(3):
            try:
                # 使用UnivariateSpline进行平滑
                spline = UnivariateSpline(u, streamline[:, dim], s=smoothing_factor)
                smoothed_streamline[:, dim] = spline(u)
            except:
                # 如果B样条失败，使用原始数据
                smoothed_streamline[:, dim] = streamline[:, dim]
        
        return smoothed_streamline
        
    except Exception as e:
        print(f"B样条平滑失败: {e}")
        return streamline

def gaussian_smooth(streamline, sigma=1.0):
    """使用高斯滤波进行平滑"""
    try:
        streamline = np.array(streamline)
        smoothed_streamline = np.zeros_like(streamline)
        
        for dim in range(3):
            smoothed_streamline[:, dim] = gaussian_filter1d(streamline[:, dim], sigma=sigma)
        
        return smoothed_streamline
    except Exception as e:
        print(f"高斯平滑失败: {e}")
        return streamline

def moving_average_smooth(streamline, window_size=3):
    """使用移动平均进行平滑"""
    try:
        streamline = np.array(streamline)
        n_points = len(streamline)
        
        if n_points < window_size:
            return streamline
        
        smoothed_streamline = np.zeros_like(streamline)
        half_window = window_size // 2
        
        for i in range(n_points):
            start_idx = max(0, i - half_window)
            end_idx = min(n_points, i + half_window + 1)
            smoothed_streamline[i] = np.mean(streamline[start_idx:end_idx], axis=0)
        
        return smoothed_streamline
    except Exception as e:
        print(f"移动平均平滑失败: {e}")
        return streamline

def parametric_spline_smooth(streamline, smoothing_factor=None, n_output_points=None):
    """使用参数化样条进行平滑"""
    try:
        streamline = np.array(streamline)
        n_points = len(streamline)
        
        if n_points < 4:
            return streamline
        
        if n_output_points is None:
            n_output_points = n_points
        
        # 使用splprep进行参数化样条拟合
        tck, u = splprep([streamline[:, 0], streamline[:, 1], streamline[:, 2]], 
                        s=smoothing_factor, k=3)
        
        # 重新采样
        u_new = np.linspace(0, 1, n_output_points)
        smoothed_points = splev(u_new, tck)
        
        return np.column_stack(smoothed_points)
        
    except Exception as e:
        print(f"参数化样条平滑失败: {e}")
        return streamline

def generate_centroid_bundles(base_dir, threshold=10.0, smooth_method='combined', smooth_params=None):
    """
    为每个小类别中每个人生成一个平滑的中心束文件
    
    参数:
        base_dir: 包含fbc_cleaned_trks目录的基础目录
        threshold: QuickBundles算法的阈值参数，用于确定聚类的紧密程度
        smooth_method: 平滑方法 ('bspline', 'gaussian', 'moving_average', 'combined', 'parametric')
        smooth_params: 平滑参数字典
    """
    
    if smooth_params is None:
        smooth_params = {
            'smoothing_factor': None,  # B样条平滑因子，None为自动
            'sigma': 1.0,             # 高斯平滑标准差
            'window_size': 3          # 移动平均窗口大小
        }
    
    # 遍历base_dir下的所有分类目录
    for category_dir in os.listdir(base_dir):
        category_path = os.path.join(base_dir, category_dir)
        
        # 跳过非目录文件
        if not os.path.isdir(category_path):
            continue

        # 创建centroids_avg_points目录
        output_dir = os.path.join(category_path, 'centroids_avg_points')
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # 检查是否存在FBC清洗后的目录
        fbc_dir = os.path.join(category_path, 'fbc_cleaned_trks')
        if not os.path.exists(fbc_dir):
            print(f"跳过: 找不到FBC清洗结果目录 {fbc_dir}")
            continue

        ######################
        # fbc_dir = '/data/mzx/Results2/clusters/6_7/fbc_cleaned_trks/'
        # output_dir = '/data/mzx/Results2/clusters/6_7/centroids_avg_points/'
        # category_dir = '6_7'

        ######################
    
        # 遍历所有小类别目录
        for cluster_dir in os.listdir(fbc_dir):
            if not os.path.isdir(os.path.join(fbc_dir, cluster_dir)) or not cluster_dir.startswith('cluster_'):
                continue
            
            cluster_path = os.path.join(fbc_dir, cluster_dir)
            cluster_label = cluster_dir.split('_')[1]
            
            # 在centroids_avg_points下创建对应的cluster目录
            cluster_output_dir = os.path.join(output_dir, f'cluster_{cluster_label}')
            if not os.path.exists(cluster_output_dir):
                os.makedirs(cluster_output_dir)
            
            print(f"处理类别 {category_dir} 的聚类 {cluster_label}...")

            # 获取该类别的参考trk文件路径
            reference_trk_path = os.path.join(base_dir, category_dir, 'clustered_trks', f'cluster_{cluster_label}.trk')

            # 计算该类别纤维束的平均长度和采样点数量
            nb_points = 20  # 默认值

            if not os.path.exists(reference_trk_path):
                print(f"跳过: 找不到参考trk文件 {reference_trk_path}")
                nb_points = 20  # 如果没有参考文件，使用默认值
            else:
                ref_sft = load_trk(reference_trk_path, reference="same", bbox_valid_check=False)
                streamlines = ref_sft.streamlines
                if len(streamlines) > 0:
                    # 计算所有流线的平均长度
                    mean_length = np.mean([length(s) for s in streamlines])
                    # 采样点设为平均长度除以2
                    nb_points = int(np.ceil(mean_length / 2))
                    print(f"类别 {category_dir} 聚类 {cluster_label} 的平均长度: {mean_length:.2f}，采样点数: {nb_points}")

            
            # 为该聚类收集所有人员的信息
            cluster_subject_info = []
            # 用于存储该聚类的所有中心束，以便进行方向对齐
            cluster_centroids = []
            cluster_centroids_info = []
            
            # 遍历该聚类下的所有trk文件（每个文件对应一个人员）
            for trk_file in os.listdir(cluster_path):
                if trk_file.endswith('_fbc.trk'):
                    # 从文件名提取subject_id (例如 "subject1_fbc.trk" -> "subject1")
                    subject_id = trk_file.replace('_fbc.trk', '')
                    trk_path = os.path.join(cluster_path, trk_file)
                    
                    
                    # 加载该人员的流线
                    sft = load_trk(trk_path, reference="same", bbox_valid_check=False)
                    streamlines = sft.streamlines


                    # 如果流线数量足够，应用QuickBundles生成中心束
                    if len(streamlines) > 0:
                        # 过滤掉长度小于10的流线
                        lengths = [length(s) for s in streamlines]
                        valid_streamlines = Streamlines([s for s, l in zip(streamlines, lengths) if l >= 10])
                        
                        if len(valid_streamlines) < 1:
                            print(f"警告: 主体 {subject_id} 的流线数量不足")
                            continue
                        
                        
                        
                        # 使用动态计算的采样点数量
                        feature = ResampleFeature(nb_points=nb_points)
                        metric = AveragePointwiseEuclideanMetric(feature)

                        qb = QuickBundles(threshold=threshold, metric=metric)
                        clusters = qb.cluster(valid_streamlines)
                        
                        # 获取最大簇的中心束
                        if len(clusters) >= 1:
                            # 找出最大的簇
                            max_cluster = clusters[0]
                            for cluster in clusters:
                                if len(cluster) > len(max_cluster):
                                    max_cluster = cluster
                            
                            centroid = max_cluster.centroid
                            
                            # ========== 对中心束进行平滑处理 ==========
                            # print(f"对主体 {subject_id} 的中心束进行平滑处理 (方法: {smooth_method})")
                            
                            # 应用平滑
                            if smooth_method == 'parametric':
                                smoothed_centroid = parametric_spline_smooth(
                                    centroid, 
                                    smoothing_factor=smooth_params.get('smoothing_factor'),
                                    n_output_points=nb_points
                                )
                            else:
                                smoothed_centroid = smooth_streamline(
                                    centroid, 
                                    method=smooth_method,
                                    smoothing_factor=smooth_params.get('smoothing_factor'),
                                    sigma=smooth_params.get('sigma', 1.0)
                                )
                            
                            # 确保平滑后的点数正确
                            if len(smoothed_centroid) != nb_points:
                                # 重新采样到指定点数
                                smoothed_centroid = set_number_of_points(
                                    [smoothed_centroid], nb_points
                                )[0]
                            
                            # 将中心束和相关信息添加到列表中，待后续方向对齐
                            cluster_centroids.append(smoothed_centroid)
                            cluster_centroids_info.append({
                                'subject_id': subject_id,
                                'centroid': smoothed_centroid,
                                'original_centroid': centroid,
                                'sft': sft,
                                'streamlines_count': len(streamlines),
                                'clusters_count': len(clusters)
                            })
                            
                            # 记录该人员的信息
                            cluster_subject_info.append({
                                'subject_id': subject_id,
                                'cluster': cluster_label,
                                'category': category_dir,
                                'original_streamlines': len(streamlines),
                                'nb_points': nb_points,
                                'smooth_method': smooth_method
                            })
                            
                            if len(clusters) > 1:
                                print(f"警告: 主体 {subject_id} 有多个流线簇，选择最大簇")
                                
                        else:
                            print(f"警告: 主体 {subject_id} 没有找到流线簇")
                    else:
                        print(f"警告: 主体 {subject_id} 没有流线")
            
            # ========== 对该聚类的所有中心束进行方向对齐 ==========
            if len(cluster_centroids) > 0:
                print(f"对聚类 {cluster_label} 的 {len(cluster_centroids)} 个中心束进行方向对齐...")
                
                # 使用第一个中心束作为参考
                reference_centroid = cluster_centroids[0]
                
                # 对齐所有中心束的方向
                aligned_centroids = align_streamline_direction(reference_centroid, cluster_centroids)
                
                # 保存方向对齐后的中心束
                for i, centroid_info in enumerate(cluster_centroids_info):
                    subject_id = centroid_info['subject_id']
                    aligned_centroid = aligned_centroids[i]
                    
                    # 创建包含该人中心束的StatefulTractogram
                    person_centroids_sft = StatefulTractogram(
                        [aligned_centroid],
                        centroid_info['sft'].space_attributes,
                        Space.RASMM,
                        origin=Origin.TRACKVIS
                    )
                    
                    # 1. 保存为trk文件 - 直接保存在cluster目录下
                    output_path = os.path.join(cluster_output_dir, f"{subject_id}.trk")
                    save_trk(person_centroids_sft, output_path, bbox_valid_check=False)
                    
                    # 2. 为MATLAB创建数据结构并保存
                    matlab_data = {
                        'centroid': np.array(aligned_centroid),
                        'original_centroid': np.array(centroid_info['original_centroid']),  # 保存原始未平滑的版本
                        'smoothed_centroid': np.array(centroid_info['centroid']),  # 保存平滑但未对齐的版本
                        'subject_id': subject_id,
                        'cluster_info': {
                            'label': int(cluster_label),
                            'category': category_dir,
                            'nb_points': nb_points,
                            'original_streamlines': centroid_info['streamlines_count'],
                            'direction_aligned': True
                        }
                    }
                    
                    # 保存为MAT文件
                    mat_output_path = os.path.join(cluster_output_dir, f"{subject_id}.mat")
                    savemat(mat_output_path, matlab_data)
                    
                
                # 3. 保存该聚类的主体信息到CSV文件
                if cluster_subject_info:
                    subjects_info_df = pd.DataFrame(cluster_subject_info)
                    subjects_info_path = os.path.join(cluster_output_dir, f"cluster_{cluster_label}_subjects_info.csv")
                    subjects_info_df.to_csv(subjects_info_path, index=False)
                    
                else:
                    print(f"警告: 聚类 {cluster_label} 没有找到有效的中心束")
            else:
                print(f"警告: 聚类 {cluster_label} 没有找到任何中心束")

    print("所有平滑和方向对齐的中心束生成完成。")

if __name__ == "__main__":
    base_dir = '/data/mzx/Results2/clusters/'
    
    # 设置QuickBundles阈值，可根据数据特性调整
    threshold = 100.0
    
    # 平滑参数设置
    smooth_params = {
        'smoothing_factor': None,  # None为自动计算
        'sigma': 1.5,             # 高斯平滑标准差
        'window_size': 3          # 移动平均窗口大小
    }
    
    # 可选的平滑方法：
    # 'bspline' - B样条平滑（推荐用于保持形状）
    # 'gaussian' - 高斯滤波（快速，适度平滑）
    # 'moving_average' - 移动平均（简单有效）
    # 'combined' - B样条+轻微高斯（推荐，效果最好）
    # 'parametric' - 参数化样条（最平滑，但可能改变形状较多）
    
    smooth_method = 'gaussian'  # 推荐使用combined方法
    
    generate_centroid_bundles(base_dir, threshold, smooth_method, smooth_params)

# nohup python generate_centroids_point.py > generate_centroids.log 2>&1 &