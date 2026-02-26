import os
import sys
import numpy as np
from typing import Optional
from scipy.io import savemat
from nibabel import load as load_nifti
from dipy.io.streamline import load_trk
from dipy.tracking.streamline import set_number_of_points


import numpy as np

# ========== 方向对齐简化版本 ==========
ENFORCE_AXIS = None  # 可设为 '+z' 等；不需要则保持 None
# 已移除复杂的配置和函数(resample, avg_point_dist, discrete_frechet)

def _orientation_decide(ref, cand, cfg=None):
    ref_v = ref[-1] - ref[0]
    cand_v = cand[-1] - cand[0]
    
    nr = np.linalg.norm(ref_v)
    nc = np.linalg.norm(cand_v)
    
    if nr < 1e-3 or nc < 1e-3:
        return False, 0.0, {'short': True}
    
    # 归一化方向
    ref_u = ref_v / nr
    cand_u = cand_v / nc
    
    # 点积
    dot_f = np.dot(ref_u, cand_u)
    dot_b = np.dot(ref_u, -cand_u)
    
    # 端点距离
    ep_f = np.linalg.norm(cand[0]-ref[0]) + np.linalg.norm(cand[-1]-ref[-1])
    ep_b = np.linalg.norm(cand[-1]-ref[0]) + np.linalg.norm(cand[0]-ref[-1])
    
    # 简化评分:点积70% + 端点距离30%
    score_f = 0.7 * dot_f - 0.3 * ep_f
    score_b = 0.7 * dot_b - 0.3 * ep_b
    
    flip = score_b > score_f
    score = score_f - score_b
    
    info = {
        'score': float(score),
        'ambiguous': False,
        'dot_f': float(dot_f),
        'dot_b': float(dot_b)
    }
    return flip, score, info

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
    """简化版:多数投票对齐"""
    if len(streamlines) <= 1:
        return streamlines
    
    # 收集所有方向向量
    dirs = []
    for sl in streamlines:
        v = sl[-1] - sl[0]
        n = np.linalg.norm(v)
        dirs.append(v/n if n > 1e-8 else np.zeros(3))
    
    # 计算平均方向
    mean_dir = np.mean(dirs, axis=0)
    norm_mean = np.linalg.norm(mean_dir)
    
    if norm_mean < 1e-8:
        return streamlines
    
    mean_dir = mean_dir / norm_mean
    
    # 对齐到平均方向
    aligned = []
    for i, sl in enumerate(streamlines):
        if np.dot(dirs[i], mean_dir) < 0:
            aligned.append(sl[::-1])
        else:
            aligned.append(sl)
    
    # 解剖轴约束
    aligned = _apply_enforce_axis(aligned, ENFORCE_AXIS)
    return aligned

def align_streamline_direction(reference, streamlines):
    """
    方向对齐:
    1) 相对参考流线逐条判决(仅用点积+端点)
    2) 多数投票统一方向
    3) 可选 ENFORCE_AXIS 约束
    
    """
    ref = np.asarray(reference)
    out = []
    
    for i, sl in enumerate(streamlines):
        sl_arr = np.asarray(sl)
        if i == 0 and np.allclose(sl_arr, ref):
            out.append(sl_arr)
            continue
        
        flip, score, info = _orientation_decide(ref, sl_arr)
        out.append(sl_arr[::-1] if flip else sl_arr)
    
    # 组统一
    out = _group_unify(out)
    
    # 返回列表或Streamlines对象
    try:
        from dipy.tracking.streamline import Streamlines
        return Streamlines(out)
    except ImportError:
        return out

def _world_to_voxel(affine_inv: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    pt_h = np.append(xyz, 1.0)
    ijk = affine_inv @ pt_h
    return ijk[:3]

def _voxel_world(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    pt_h = np.append(ijk, 1.0)
    xyz = affine @ pt_h
    return xyz[:3]


def _sample_volume_linear(vol: np.ndarray, coords_vox: np.ndarray) -> np.ndarray:
    """三线性插值：coords_vox 是体素坐标（浮点）。返回每个点的体素值。"""
    nx, ny, nz = vol.shape[:3]
    vals = np.zeros(len(coords_vox), dtype=float)
    for i, (x, y, z) in enumerate(coords_vox):
        if x < 0 or y < 0 or z < 0 or x > nx - 1 or y > ny - 1 or z > nz - 1:
            continue
        x0 = int(np.floor(x)); y0 = int(np.floor(y)); z0 = int(np.floor(z))
        x1 = min(x0 + 1, nx - 1); y1 = min(y0 + 1, ny - 1); z1 = min(z0 + 1, nz - 1)
        xd = x - x0; yd = y - y0; zd = z - z0
        c000 = vol[x0, y0, z0]; c100 = vol[x1, y0, z0]; c010 = vol[x0, y1, z0]; c110 = vol[x1, y1, z0]
        c001 = vol[x0, y0, z1]; c101 = vol[x1, y0, z1]; c011 = vol[x0, y1, z1]; c111 = vol[x1, y1, z1]
        c00 = c000 * (1 - xd) + c100 * xd; c01 = c001 * (1 - xd) + c101 * xd
        c10 = c010 * (1 - xd) + c110 * xd; c11 = c011 * (1 - xd) + c111 * xd
        c0 = c00 * (1 - yd) + c10 * yd; c1 = c01 * (1 - yd) + c11 * yd
        vals[i] = c0 * (1 - zd) + c1 * zd
    return vals


def extract_fa_along_centroids(
    base_dir: str,
    dti_data_dir: str,
    fa_filename: str = 'FA_to_atlas.nii',
    output_dir_name: str = 'fa_along_centroids',
    overwrite: bool = False,
    n_points: Optional[int] = None,
    sample_mode: str = 'nearest',  # 'nearest' | 'linear'
):
    """提取每个受试者在各 cluster 中所有流线上逐点 FA，并在流线维度做平均。

    步骤：方向矫正 -> 统一重采样到目标点数 -> 对每条流线逐点读取 FA（最近邻或线性插值）-> 在同一点位上对所有流线取平均，得到该 subject 的代表序列。
    目标点数 n_points 若未提供，将优先使用该 cluster 在 centroids_avg_points 中的中心束点数；若不可得，则回退为 120。
    """
    print("开始提取 FA（多流线取值后点位平均）...")

    subject_map = {}
    for d in os.listdir(dti_data_dir):
        full_path = os.path.join(dti_data_dir, d)
        if not os.path.isdir(full_path):
            continue
        key = d.split('_', 1)[0]
        subject_map[key] = full_path

    categories = [c for c in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, c))]
    for cat in categories:
        fbc_root = os.path.join(base_dir, cat, 'fbc_cleaned_trks')
        if not os.path.isdir(fbc_root):
            print(f"[跳过] {cat}: 无 fbc_cleaned_trks")
            continue
        out_root = os.path.join(base_dir, cat, output_dir_name)
        os.makedirs(out_root, exist_ok=True)

        cluster_dirs = [
            d for d in os.listdir(fbc_root)
            if d.startswith('cluster_') and os.path.isdir(os.path.join(fbc_root, d))
        ]
        for cdir in cluster_dirs:
            label = cdir.split('_', 1)[1]
            c_path = os.path.join(fbc_root, cdir)
            out_cluster = os.path.join(out_root, cdir)
            os.makedirs(out_cluster, exist_ok=True)
            print(f"分类 {cat} / 聚类 {label} ...")

            trk_files = [f for f in os.listdir(c_path) if f.endswith('.trk')]
            for trk_file in trk_files:
                sid = trk_file.replace('_fbc.trk', '') if trk_file.endswith('_fbc.trk') else trk_file[:-4]
                subj_dir = subject_map.get(sid)
                if subj_dir is None:
                    print(f"  [警告] 缺少受试者目录: {sid}")
                    continue
                fa_path = os.path.join(subj_dir, 'registrate', fa_filename)
                if not os.path.exists(fa_path):
                    if os.path.exists(fa_path + '.gz'):
                        fa_path = fa_path + '.gz'
                    else:
                        print(f"  [警告] 未找到 FA: {fa_path}")
                        continue

                mat_out = os.path.join(out_cluster, f"{cat}_cluster_{label}_{sid}_fa.mat")


                trk_path = os.path.join(c_path, trk_file)
                sft = load_trk(trk_path, reference="same", bbox_valid_check=False)
                sls = [np.asarray(sl) for sl in sft.streamlines]
                if not sls:
                    print(f"  [警告] 空 streamline {trk_file}")
                    continue

                # 确定目标点数与参考中心束：必须使用该 cluster 已有中心束
                cent_dir = os.path.join(base_dir, cat, 'centroids_avg_points', f'cluster_{label}')
                if not os.path.isdir(cent_dir):
                    print(f"  [跳过] 缺少中心束目录: {cent_dir}")
                    continue
                cent_trks = [f for f in os.listdir(cent_dir) if f.endswith('.trk')]
                if not cent_trks:
                    print(f"  [跳过] {cent_dir} 下未找到任何中心束 .trk")
                    continue
                # 取第一条中心束作为参考
                try:
                    cent_sft = load_trk(os.path.join(cent_dir, cent_trks[0]), reference="same", bbox_valid_check=False)
                    cent_stream = np.asarray(list(cent_sft.streamlines)[0])
                except Exception as e:
                    print(f"  [跳过] 读取参考中心束失败: {e}")
                    continue
                # target_points 优先用参数，否则用中心束点数
                target_points = n_points if n_points is not None else int(cent_stream.shape[0])

                # 重采样并逐条取值
                resampled = []
                for sl in sls:
                    if len(sl) < 2:
                        continue
                    resl = set_number_of_points(sl, target_points)
                    resampled.append(np.asarray(resl))
                if not resampled:
                    print(f"  [警告] 无可用重采样 {sid}")
                    continue

                # 方向对齐：使用该 cluster 的参考中心束（同样重采样到 target_points）
                ref_centroid = set_number_of_points(cent_stream, target_points)
                aligned = align_streamline_direction(reference=ref_centroid, streamlines=resampled)
                sls_res_aligned = [np.asarray(sl) for sl in aligned]

                fa_img = load_nifti(fa_path)
                fa_data = fa_img.get_fdata()
                affine = fa_img.affine
                inv_aff = np.linalg.inv(affine)

                fa_stack = []  # (n_streamlines, target_points)
                for resl in sls_res_aligned:
                    vox = np.array([_world_to_voxel(inv_aff, p) for p in resl])
                    if sample_mode == 'linear':
                        vals = _sample_volume_linear(fa_data, vox)
                    else:
                        idx = np.round(vox).astype(int)
                        sx, sy, sz = fa_data.shape[:3]
                        vv = []
                        for (ix, iy, iz) in idx:
                            if 0 <= ix < sx and 0 <= iy < sy and 0 <= iz < sz:
                                vv.append(fa_data[ix, iy, iz])
                            else:
                                vv.append(0.0)
                        vals = np.array(vv, dtype=float)
                    fa_stack.append(vals)
                fa_stack = np.vstack(fa_stack)

                # 跨流线点位平均，得到代表序列与代表坐标（平均坐标）
                fa_vals = np.mean(fa_stack, axis=0)
                coords_avg = np.mean(np.stack(sls_res_aligned, axis=0), axis=0)

                out_dict = {
                    'person_ids': np.array([sid], dtype=object),
                    'cluster_info': {
                        'label': int(label),
                        'category': cat,
                        'person_id': sid,
                        'n_points': int(fa_vals.shape[0]),
                        'n_streamlines': int(len(resampled)),
                        'sample_mode': sample_mode,
                    },
                    f'subject_{sid}': fa_vals,
                    f'subject_{sid}_coords': coords_avg,
                }

                try:
                    savemat(mat_out, out_dict)
                except Exception as e:
                    print(f"  [错误] 保存失败 {mat_out}: {e}")
        print(f"  完成分类 {cat} 的所有聚类。")

    print("全部 FA 提取结束。")


if __name__ == '__main__':
    base_dir = '/data/mzx/Results2/clusters/'
    dti_data_dir = '/data/mzx/data/MDD_dataset/'
    extract_fa_along_centroids(base_dir, dti_data_dir,
                               fa_filename='FA_to_atlas.nii',
                               overwrite=False,
                               n_points=None,
                               sample_mode='nearest')

# 用法: nohup python extract_FA_along_centroids.py > extract_FA.log 2>&1 &