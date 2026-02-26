"""FA 组间（患者 vs 健康）沿中心束点位 t 检验分析。


"""

from __future__ import annotations
import os
import glob
import pickle
import numpy as np
import pandas as pd
import scipy.io as sio
from typing import Dict, List, Tuple
from statsmodels.stats.multitest import fdrcorrection
from scipy import stats as scistats
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------- 配置区域 --------------------------- #
FA_RESULTS_ROOT = '/data/mzx/Results2/clusters/'  # 输入根目录
OUTPUT_ROOT = '/data/mzx/Results2/fa_group_ttest'  # 输出根目录

# --------------------------- 组别判定规则 --------------------------- #
def classify_subject(subject_id: str) -> str:
    sid = subject_id.upper()
    if sid.startswith('HE'):
        return 'healthy'
    if sid.startswith('DP') or sid.startswith('YAO'):
        return 'patient'
    return 'unknown'


def collect_fa_mat_files(root: str) -> List[str]:
    pattern = os.path.join(root, '**', 'fa_along_centroids', '**', '*_fa.mat')
    files = glob.glob(pattern, recursive=True)
    files = [f for f in files if os.path.isfile(f)]
    print(f"发现 FA MAT 文件: {len(files)}")
    return files


def parse_cluster_and_subject(filename: str) -> Tuple[str, str, str]:
    """解析文件名: category_cluster_<clusterLabel>_<subject>_fa.mat -> (category, cluster_label, subject_id)
    返回 (cluster_id, category, subject_id) 其中 cluster_id = category_cluster_<clusterLabel>"""
    base = os.path.basename(filename)
    parts = base.split('_')
    # 期望: <category> _ cluster _ <label> _ <subject> _ fa.mat
    if len(parts) < 6 or parts[2] != 'cluster':
        raise ValueError(f"文件命名不符合约定: {base}")
    category = parts[0]+'_'+parts[1]
    cluster_label = parts[3]
    subject_id = parts[-2]  # 倒数第二个
    cluster_id = f"{category}_cluster_{cluster_label}"
    return cluster_id, category, subject_id


def integrate_fa_group_data(fa_files: List[str]) -> Dict:
    data = {
        'clusters': [],            # cluster_id list
        'subjects': [],            # global subject list (unique order)
        'subject_groups': [],      # parallel to subjects
        'fa_points': [],           # list over clusters -> list over subjects index -> fa vector (or None)
        'cluster_meta': {},        # cluster_id -> meta info
    }

    subject_index = {}
    cluster_index = {}
    point_counts = {}  # cluster -> expected length (用于一致性检查)

    for i, fp in enumerate(sorted(fa_files)):
        try:
            cluster_id, category, sid = parse_cluster_and_subject(fp)
        except Exception as e:
            print(f"[跳过] {fp}: {e}")
            continue

        # 载入 MAT
        try:
            mat = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)
        except Exception as e:
            print(f"[警告] 读取失败 {fp}: {e}")
            continue

        field_name = f'subject_{sid}'
        if field_name not in mat:
            print(f"[警告] {fp} 缺少字段 {field_name}")
            continue
        fa_vec = np.array(mat[field_name]).astype(float).ravel()
        if fa_vec.size == 0:
            print(f"[警告] {fp} FA 向量为空")
            continue

        # 注册 subject
        if sid not in subject_index:
            subj_group = classify_subject(sid)
            if subj_group == 'unknown':
                print(f"[提示] 受试者 {sid} 组别未知 (按规则未匹配 HE/DP/YAO)，统计时将忽略其所在 cluster 的对应点")
            subject_index[sid] = len(data['subjects'])
            data['subjects'].append(sid)
            data['subject_groups'].append(subj_group)

            # 扩展已有 cluster 的占位
            for cfa in data['fa_points']:
                cfa.append(None)

        sidx = subject_index[sid]

        # 注册 cluster
        if cluster_id not in cluster_index:
            cluster_index[cluster_id] = len(data['clusters'])
            data['clusters'].append(cluster_id)
            data['fa_points'].append([None] * len(data['subjects']))
            data['cluster_meta'][cluster_id] = {
                'category': category,
                'example_file': fp,
            }

        cidx = cluster_index[cluster_id]

        # 检查点数一致
        if cluster_id not in point_counts:
            point_counts[cluster_id] = fa_vec.size
        else:
            if fa_vec.size != point_counts[cluster_id]:
                print(f"[警告] {cluster_id}/{sid} 点数 {fa_vec.size} 与期望 {point_counts[cluster_id]} 不一致，跳过该受试者")
                continue

        # 存储
        data['fa_points'][cidx][sidx] = fa_vec

    print(f"整合完成: subjects={len(data['subjects'])}, clusters={len(data['clusters'])}")
    grp_counts = pd.Series(data['subject_groups']).value_counts().to_dict()
    print(f"组别分布: {grp_counts}")
    return data


def compute_group_ttests(data: Dict, fdr_alpha: float = 0.05, min_group_n: int = 5, welch: bool = True):
    """对每个 cluster 的每个点进行组间 t 检验。"""
    results = {}
    subjects = data['subjects']
    groups = data['subject_groups']
    healthy_idx = [i for i,g in enumerate(groups) if g == 'healthy']
    patient_idx = [i for i,g in enumerate(groups) if g == 'patient']
    print(f"Healthy n={len(healthy_idx)}, Patient n={len(patient_idx)}")

    for cidx, cluster_id in enumerate(data['clusters']):
        subj_fa_list = data['fa_points'][cidx]
        # 过滤 None
        fa_matrix = []
        valid_subject_indices = []
        for sidx, vec in enumerate(subj_fa_list):
            if vec is not None:
                fa_matrix.append(vec)
                valid_subject_indices.append(sidx)
        if not fa_matrix:
            print(f"[跳过] {cluster_id} 无数据")
            continue
        fa_matrix = np.vstack(fa_matrix)  # (n_valid, n_points)
        n_points = fa_matrix.shape[1]

        # 构建两组矩阵 (保持点数)
        h_rows = [i for i in range(fa_matrix.shape[0]) if valid_subject_indices[i] in healthy_idx]
        p_rows = [i for i in range(fa_matrix.shape[0]) if valid_subject_indices[i] in patient_idx]
        if len(h_rows) < min_group_n or len(p_rows) < min_group_n:
            print(f"[警告] {cluster_id} 样本不足 (healthy={len(h_rows)}, patient={len(p_rows)}) 跳过统计")
            continue
        H = fa_matrix[h_rows, :]
        P = fa_matrix[p_rows, :]

        t_stats = np.zeros(n_points)
        p_values = np.zeros(n_points)
        effect_sizes = np.zeros(n_points)

        for pt in range(n_points):
            h = H[:, pt]
            p = P[:, pt]
            # 去除 NaN
            h = h[~np.isnan(h)]
            p = p[~np.isnan(p)]
            if len(h) < 3 or len(p) < 3:
                t_stats[pt] = np.nan
                p_values[pt] = np.nan
                effect_sizes[pt] = np.nan
                continue
            t, pval = scistats.ttest_ind(h, p, equal_var=not welch)
            t_stats[pt] = t
            p_values[pt] = pval
            # Cohen d
            var_h = np.var(h, ddof=1)
            var_p = np.var(p, ddof=1)
            pooled = np.sqrt(((len(h)-1)*var_h + (len(p)-1)*var_p) / (len(h)+len(p)-2)) if (len(h)+len(p)-2) > 0 else np.nan
            if pooled and pooled > 0:
                effect_sizes[pt] = (np.mean(h) - np.mean(p)) / pooled
            else:
                effect_sizes[pt] = np.nan

        valid_mask = ~np.isnan(p_values)
        p_fdr = np.full_like(p_values, np.nan)
        if np.any(valid_mask):
            _, p_corr = fdrcorrection(p_values[valid_mask], alpha=fdr_alpha)
            p_fdr[valid_mask] = p_corr

        results[cluster_id] = {
            't_stats': t_stats,
            'p_values': p_values,
            'p_values_fdr': p_fdr,
            'effect_sizes': effect_sizes,
            'healthy_n': len(h_rows),
            'patient_n': len(p_rows),
            'cluster_meta': data['cluster_meta'][cluster_id],
        }

        print(f"{cluster_id}: 有效点 {np.sum(~np.isnan(p_values))}, 未校正显著 {np.sum(p_values < 0.05)}, FDR 显著 {np.sum(p_fdr < 0.05)}")

    return results


def visualize_cluster_ttests(results: Dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for cluster_id, res in results.items():
        t = res['t_stats']; p = res['p_values']; pf = res['p_values_fdr']; d = res['effect_sizes']
        n_points = len(t)
        points = np.arange(n_points)
        sig_classes = np.zeros(n_points, dtype=int)
        sig_classes[p < 0.05] = 1
        sig_classes[pf < 0.05] = 2

        if np.sum(pf < 0.05) == 0 and np.sum(p < 0.05) == 0:
            # 仍然保存一个简洁图，方便审查
            pass

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4,1, figsize=(14,14), gridspec_kw={'height_ratios':[3,3,3,1]})
        fig.suptitle(f'{cluster_id} Group FA t-test', fontsize=16)
        ax1.plot(points, t, 'b-', lw=1)
        ax1.axhline(0,color='k',alpha=0.3)
        ax1.axhline(2,color='r',ls='--',alpha=0.4); ax1.axhline(-2,color='r',ls='--',alpha=0.4)
        ax1.set_ylabel('t')
        ax1.grid(alpha=0.25)

        ax2.plot(points, -np.log10(p), 'steelblue', lw=1, label='p')
        ax2.plot(points, -np.log10(pf), 'crimson', lw=1, label='FDR p')
        ax2.axhline(-np.log10(0.05), color='k', ls='--', alpha=0.4)
        ax2.set_ylabel('-log10 p')
        ax2.grid(alpha=0.25); ax2.legend()

        ax3.plot(points, d, 'g-', lw=1)
        ax3.axhline(0,color='k',alpha=0.3)
        for thr,c in [(0.2,'#999'),(0.5,'orange'),(0.8,'red')]:
            ax3.axhline(thr,color=c,ls='--',alpha=0.4)
            ax3.axhline(-thr,color=c,ls='--',alpha=0.4)
        ax3.set_ylabel('Cohen d')
        ax3.grid(alpha=0.25)

        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(['white','yellow','red'])
        ax4.imshow(sig_classes[np.newaxis,:], aspect='auto', cmap=cmap, vmin=0, vmax=2)
        ax4.set_yticks([])
        ax4.set_xlabel('Fiber Points')
        ax4.set_title('Significance (white=ns, yellow=p<0.05, red=FDR)')
        legend_patches = [Patch(facecolor='white', edgecolor='k', label='NS'),
                          Patch(facecolor='yellow', edgecolor='k', label='p<0.05'),
                          Patch(facecolor='red', edgecolor='k', label='FDR<0.05')]
        ax4.legend(handles=legend_patches, loc='upper right', ncol=3, fontsize=8)

        plt.tight_layout(rect=[0,0.03,1,0.97])
        fig.savefig(os.path.join(out_dir, f'{cluster_id}_group_ttest.png'), dpi=300)
        plt.close(fig)


def export_results(data: Dict, results: Dict, out_root: str):
    os.makedirs(out_root, exist_ok=True)
    # 1. Cluster summary
    summary_rows = []
    for cid,res in results.items():
        p = res['p_values']; pf = res['p_values_fdr']; d = res['effect_sizes']
        valid = ~np.isnan(p)
        if np.sum(valid)==0:
            continue
        summary_rows.append({
            'Cluster_ID': cid,
            'Valid_Points': int(np.sum(valid)),
            'Sig_Uncorr_Count': int(np.sum(p[valid] < 0.05)),
            'Sig_FDR_Count': int(np.sum(pf[valid] < 0.05)),
            'Max_|d|': float(np.nanmax(np.abs(d))),
            'Healthy_N': res['healthy_n'],
            'Patient_N': res['patient_n']
        })
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows).sort_values('Sig_FDR_Count', ascending=False)
        df_sum.to_csv(os.path.join(out_root,'cluster_group_ttest_summary.csv'), index=False)
        print(f"写出 summary: {os.path.join(out_root,'cluster_group_ttest_summary.csv')}")

    # 2. Detailed per cluster
    for cid,res in results.items():
        p = res['p_values']; pf = res['p_values_fdr']; t = res['t_stats']; d = res['effect_sizes']
        rows = []
        for i in range(len(p)):
            rows.append({
                'Cluster_ID': cid,
                'Point_Index': i+1,
                't_stat': t[i],
                'p_value': p[i],
                'p_value_fdr': pf[i],
                'effect_size_d': d[i],
                'Significance': 'FDR_Significant' if (not np.isnan(pf[i]) and pf[i] < 0.05) else ('Uncorrected' if (not np.isnan(p[i]) and p[i] < 0.05) else 'NS')
            })
        df_c = pd.DataFrame(rows)
        df_c.to_csv(os.path.join(out_root,f'{cid}_point_ttest.csv'), index=False)

    # 3. Combined all clusters
    all_rows = []
    for cid,res in results.items():
        p = res['p_values']; pf = res['p_values_fdr']; t = res['t_stats']; d = res['effect_sizes']
        for i in range(len(p)):
            all_rows.append({
                'Cluster_ID': cid,
                'Point_Index': i+1,
                't_stat': t[i],
                'p_value': p[i],
                'p_value_fdr': pf[i],
                'effect_size_d': d[i]
            })
    if all_rows:
        df_all = pd.DataFrame(all_rows)
        df_all.to_csv(os.path.join(out_root,'all_clusters_point_ttests.csv'), index=False)
        print(f"写出 all points: {os.path.join(out_root,'all_clusters_point_ttests.csv')}")

    # 4. 保存整体对象
    with open(os.path.join(out_root,'fa_group_ttest_results.pkl'),'wb') as f:
        pickle.dump({'data':data,'results':results}, f)
    print(f"序列化结果写出: {os.path.join(out_root,'fa_group_ttest_results.pkl')}")


def analyze_fa_groups():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    # 1. 组别映射
    # 1. 收集 MAT
    files = collect_fa_mat_files(FA_RESULTS_ROOT)
    if not files:
        raise FileNotFoundError('未找到 *_fa.mat 文件，请确认提取脚本已运行且路径正确')
    # 2. 整合
    data = integrate_fa_group_data(files)
    # 3. 组间 t 检验
    ttest_results = compute_group_ttests(data)
    if not ttest_results:
        print('无有效 t 检验结果，流程结束')
        return
    # 4. 可视化
    figs_dir = os.path.join(OUTPUT_ROOT,'figures')
    visualize_cluster_ttests(ttest_results, figs_dir)
    # 5. 导出
    export_results(data, ttest_results, OUTPUT_ROOT)
    print('\n全部完成 ✅')


if __name__ == '__main__':
    analyze_fa_groups()