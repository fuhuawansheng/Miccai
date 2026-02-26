import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.io as sio
import scipy.stats as stats
from matplotlib.colors import ListedColormap
from statsmodels.stats.multitest import fdrcorrection
from scipy import stats as _scistats 

def analyze_jacobian(baseline_type='all'):
    """健康人与患者的雅可比行列式差异分析
    
    参数:
        baseline_type: 'all', 'perpendicular', 'lddmm', 'straight' 之一
    """
    
    # 设置参数
    lddmm_results_dir = '/data/mzx/Results2/clusters/'  # LDDMM结果文件所在目录
    
    # 定义三种基准线类型及其对应的目录
    baseline_configs = {
        'perpendicular': {
            'dir_name': 'LDDMM_Registrate',
            'description': '垂直基准线'
        },
        'lddmm': {
            'dir_name': 'LDDMM_Registrate_centroids', 
            'description': 'LDDMM迭代基准线'
        },
        'straight': {
            'dir_name': 'LDDMM_Registrate_centroid_straight',
            'description': '直线基准线'
        }
    }
    
    # 确定要分析的基准线类型
    if baseline_type == 'all':
        types_to_analyze = list(baseline_configs.keys())
    elif baseline_type in baseline_configs:
        types_to_analyze = [baseline_type]
    else:
        raise ValueError(f"不支持的基准线类型: {baseline_type}. 支持的类型: {list(baseline_configs.keys())} 或 'all'")
    
    # 分析每种基准线类型
    all_results = {}
    
    for current_type in types_to_analyze:
        print(f"\n{'='*60}")
        print(f"分析基准线类型: {baseline_configs[current_type]['description']}")
        print(f"{'='*60}")
        
        # 搜索当前基准线类型的结果文件
        search_pattern = os.path.join(lddmm_results_dir, '**', 
                                     baseline_configs[current_type]['dir_name'], 
                                     '**', '*baseline_lddmm_results.mat')
        
        print(f'正在搜索 {current_type} 基准线的结果文件...')
        print(f'搜索模式: {search_pattern}')
        
        lddmm_files = glob.glob(search_pattern, recursive=True)
        
        if not lddmm_files:
            print(f'警告: 未找到 {current_type} 基准线的LDDMM结果文件')
            continue
        
        print(f'找到 {len(lddmm_files)} 个 {current_type} 基准线的LDDMM结果文件')
        
        # 整合当前基准线类型的数据
        combined_data = integrate_lddmm_data(lddmm_files, current_type)
        
        # 进行点位级t检验分析
        print(f'\n执行 {current_type} 基准线的点位级t检验分析...')
        ttest_results = point_ttest_analysis(combined_data, current_type, transform='boxcox', welch=True)
        
        # 可视化结果
        print(f'\n生成 {current_type} 基准线的可视化结果...')
        visualize_ttest_results(combined_data, ttest_results, current_type)
        
        # 生成聚类显著性摘要CSV
        print(f'\n生成 {current_type} 基准线的聚类显著性摘要...')
        generate_cluster_ttest_summary(combined_data, ttest_results, current_type)
        
        # 保存当前基准线类型的结果
        all_results[current_type] = {
            'combined_data': combined_data,
            'ttest_results': ttest_results,
            'baseline_config': baseline_configs[current_type]
        }
    
    # 保存所有分析结果
    if all_results:
        import pickle
        results_file = '/data/mzx/Results2/jacobian_ttest_analysis_results_all_baselines.pkl'
        with open(results_file, 'wb') as f:
            pickle.dump(all_results, f)
        print(f'\n所有基准线类型的分析结果已保存到: {results_file}')
    
    # 生成基准线比较报告
    if len(all_results) > 1:
        print('\n生成基准线比较报告...')
        generate_baseline_comparison_report(all_results)
    
    print('\n所有分析完成！')
    return all_results


def integrate_lddmm_data(lddmm_files, baseline_type):
    """整合LDDMM结果数据，添加基准线类型信息"""
    
    combined_data = {
        'subjects': [],
        'clusters': [],
        'jacobian_points': [],  # 保存每个点的雅可比行列式
        'subject_types': [],    # 'healthy' 或 'patient'
        'cluster_info': {},     # 记录每个聚类的信息
        'baseline_type': baseline_type  # 添加基准线类型信息
    }
    
    num_matched = 0
    
    for i, file_path in enumerate(lddmm_files):
        print(f'处理文件 {i+1}/{len(lddmm_files)}: {os.path.basename(file_path)}')
        
        # 提取聚类信息
        path_parts = file_path.split(os.sep)
        cluster_name = None
        category_name = None
        
        for j, part in enumerate(path_parts):
            if part.startswith('cluster_'):
                cluster_name = part
                # 向前查找类别名称
                for k in range(j-1, -1, -1):
                    if not path_parts[k].startswith('LDDMM_'):
                        category_name = path_parts[k]
                        break
                break
        
        if not cluster_name:
            print(f'  警告: 无法从路径解析聚类信息: {file_path}')
            continue
        
        # 生成聚类ID，包含基准线类型信息
        cluster_id = f"{baseline_type}_{category_name}_{cluster_name}" if category_name else f"{baseline_type}_{cluster_name}"
        
        # 加载LDDMM结果数据
        try:
            lddmm_data = sio.loadmat(file_path, struct_as_record=False, squeeze_me=True)
        except:
            print(f'  警告: 无法加载MAT文件: {file_path}')
            continue
        
        # 检查数据结构
        if 'lddmm_results' not in lddmm_data:
            print(f'  警告: 文件不包含lddmm_results字段')
            continue
        
        lddmm_results = lddmm_data['lddmm_results']
        
        # 检查是否有subjects字段
        if not hasattr(lddmm_results, 'subjects'):
            print(f'  警告: 文件不包含subjects字段')
            continue
        
        # 记录聚类信息
        if cluster_id not in combined_data['cluster_info']:
            combined_data['cluster_info'][cluster_id] = {
                'cluster_name': cluster_name,
                'category_name': category_name,
                'baseline_type': baseline_type,
                'file_path': file_path
            }
        
        # 获取subjects数据
        subjects_data = lddmm_results.subjects
        
        # 处理每个被试的数据
        subject_fields = subjects_data._fieldnames if hasattr(subjects_data, '_fieldnames') else dir(subjects_data)
        
        for subject_field in subject_fields:
            if subject_field.startswith('_'):
                continue
                
            try:
                subject_data = getattr(subjects_data, subject_field)
                
                # 检查必要字段
                if not (hasattr(subject_data, 'subject_id') and 
                       hasattr(subject_data, 'jacobian_det') and
                       hasattr(subject_data, 'subject_type')):
                    continue
                
                subject_id = subject_data.subject_id
                jacobian_det = subject_data.jacobian_det
                subject_type = subject_data.subject_type
                
                # 检查雅可比行列式是否有效
                if isinstance(jacobian_det, np.ndarray) and not np.all(np.isnan(jacobian_det)):
                    
                    # 检查该被试是否已经存在
                    try:
                        subj_idx = combined_data['subjects'].index(subject_id)
                    except ValueError:
                        # 添加新被试
                        subj_idx = len(combined_data['subjects'])
                        combined_data['subjects'].append(subject_id)
                        combined_data['subject_types'].append(subject_type)
                    
                    # 检查该聚类是否已存在
                    try:
                        cluster_idx = combined_data['clusters'].index(cluster_id)
                    except ValueError:
                        cluster_idx = len(combined_data['clusters'])
                        combined_data['clusters'].append(cluster_id)
                        combined_data['jacobian_points'].append([])
                    
                    # 确保jacobian_points列表大小足够
                    while len(combined_data['jacobian_points'][cluster_idx]) <= subj_idx:
                        combined_data['jacobian_points'][cluster_idx].append(None)
                    
                    # 存储雅可比行列式数据
                    combined_data['jacobian_points'][cluster_idx][subj_idx] = jacobian_det
                    
                    num_matched += 1
                    
            except Exception as e:
                print(f'  警告: 处理被试 {subject_field} 时出错: {str(e)}')
                continue
    
    print(f'成功整合 {num_matched} 个被试的 {baseline_type} 基准线LDDMM数据')
    
    # 统计健康人和患者数量
    healthy_count = sum(1 for t in combined_data['subject_types'] if t == 'healthy')
    patient_count = sum(1 for t in combined_data['subject_types'] if t == 'patient')
    print(f'健康人: {healthy_count} 个, 患者: {patient_count} 个')
    
    return combined_data




def point_ttest_analysis(combined_data, baseline_type, transform='none', welch=True, eps=1e-6):
    """
    对每个点位进行健康人与患者的t检验分析
    参数:
        transform: 'none' | 'log' | 'boxcox'
        welch: True 使用 Welch 检验 (equal_var=False)
        eps: 为了 log/boxcox 避免 0 的微小偏移
    """
    ttest_results = {}
    num_clusters = len(combined_data['clusters'])
    
    for c in range(num_clusters):
        cluster_id = combined_data['clusters'][c]
        print(f'分析聚类 {cluster_id} 的点位t检验 (基准线: {baseline_type}, transform={transform}, welch={welch})')
        
        cluster_jacobian = combined_data['jacobian_points'][c]
        valid_subjects = [i for i, x in enumerate(cluster_jacobian) if x is not None]
        if not valid_subjects:
            print(f'  聚类 {cluster_id} 无有效数据')
            continue
        
        reference_jacobian = cluster_jacobian[valid_subjects[0]]
        num_points = len(reference_jacobian)
        
        healthy_data, patient_data = [], []
        for s in valid_subjects:
            arr = cluster_jacobian[s]
            if arr is None or len(arr) != num_points:
                continue
            subj_type = combined_data['subject_types'][s]
            if subj_type == 'healthy':
                healthy_data.append(arr)
            elif subj_type == 'patient':
                patient_data.append(arr)
        
        healthy_data = np.array(healthy_data, dtype=float)
        patient_data = np.array(patient_data, dtype=float)
        
        print(f'  聚类 {cluster_id}: 健康 {healthy_data.shape[0]}, 患者 {patient_data.shape[0]}')
        if healthy_data.shape[0] < 5 or patient_data.shape[0] < 5:
            print('  样本过少，跳过')
            continue
        
        # 变换
        if transform != 'none':
            # 确保正值
            if np.any(healthy_data <= 0) or np.any(patient_data <= 0):
                min_pos = np.nanmin(np.concatenate([healthy_data[healthy_data>0], patient_data[patient_data>0]]))
                shift = max(eps, 0.5 * min_pos)
            else:
                shift = 0.0
            if shift > 0:
                healthy_t = healthy_data + shift
                patient_t = patient_data + shift
            else:
                healthy_t = healthy_data
                patient_t = patient_data
            
            if transform == 'log':
                healthy_data_t = np.log(healthy_t + eps)
                patient_data_t = np.log(patient_t + eps)
            elif transform == 'boxcox':
                # 按点分别估计λ（避免把所有点混合导致失真）
                healthy_data_t = healthy_t.copy()
                patient_data_t = patient_t.copy()
                for p in range(num_points):
                    col_h = healthy_t[:, p]
                    col_p = patient_t[:, p]
                    col_all = np.concatenate([col_h[~np.isnan(col_h)], col_p[~np.isnan(col_p)]])
                    # 若全相等或长度不足，保持原值
                    if len(col_all) < 3 or np.allclose(col_all, col_all[0]):
                        continue
                    try:
                        col_trans, lambda_p = _scistats.boxcox(col_all)
                        # 拆回
                        h_len = len(col_h)
                        healthy_data_t[:, p] = col_trans[:h_len]
                        patient_data_t[:, p] = col_trans[h_len:]
                    except Exception:
                        pass
                healthy_data = healthy_data_t
                patient_data = patient_data_t
            else:
                pass  # none
            if transform == 'log':
                healthy_data = healthy_data_t
                patient_data = patient_data_t
        
        # 统计
        t_stats = np.zeros(num_points)
        p_values = np.zeros(num_points)
        effect_sizes = np.zeros(num_points)
        
        for point in range(num_points):
            h = healthy_data[:, point]
            p = patient_data[:, point]
            h = h[~np.isnan(h)]
            p = p[~np.isnan(p)]
            if len(h) < 3 or len(p) < 3:
                t_stats[point] = np.nan
                p_values[point] = np.nan
                effect_sizes[point] = np.nan
                continue
            # Welch 或经典
            t_stat, p_val = stats.ttest_ind(h, p, equal_var=not welch)
            t_stats[point] = t_stat
            p_values[point] = p_val
            # 使用 Welch 情况下效应量仍可用 pooled (Hedges g 近似) 或简单 Cohen d
            var_h = np.var(h, ddof=1)
            var_p = np.var(p, ddof=1)
            pooled = np.sqrt(((len(h)-1)*var_h + (len(p)-1)*var_p) / (len(h)+len(p)-2)) if (len(h)+len(p)-2) > 0 else np.nan
            if pooled and pooled > 0:
                effect_sizes[point] = (np.mean(h) - np.mean(p)) / pooled
            else:
                effect_sizes[point] = np.nan
        
        valid_p_idx = ~np.isnan(p_values)
        p_values_fdr = np.copy(p_values)
        if np.any(valid_p_idx):
            _, p_corr = fdrcorrection(p_values[valid_p_idx], alpha=0.05)
            p_values_fdr[valid_p_idx] = p_corr
        
        ttest_results[cluster_id] = {
            't_stats': t_stats,
            'p_values': p_values,
            'p_values_fdr': p_values_fdr,
            'effect_sizes': effect_sizes,
            'healthy_data': healthy_data,
            'patient_data': patient_data,
            'healthy_mean': np.nanmean(healthy_data, axis=0),
            'patient_mean': np.nanmean(patient_data, axis=0),
            'healthy_std': np.nanstd(healthy_data, axis=0),
            'patient_std': np.nanstd(patient_data, axis=0),
            'baseline_type': baseline_type,
            'transform': transform,
            'welch': welch
        }
        
        sig_u = np.sum(p_values < 0.05)
        sig_f = np.sum(p_values_fdr < 0.05)
        print(f'  显著点(未校正): {sig_u}, FDR: {sig_f}')
    
    return ttest_results


def visualize_ttest_results(combined_data, ttest_results, baseline_type):
    """可视化t检验结果，为不同基准线类型创建独立的目录
       新增第四个子图：每个点显著性类别（白=不显著，黄=仅原始p<0.05，红=FDR显著）
    """
    save_dir = f'/data/mzx/Results2/ttest_figures_{baseline_type}'
    os.makedirs(save_dir, exist_ok=True)
    
    from matplotlib.patches import Patch

    for cluster_id, results in ttest_results.items():
        t_stats = results['t_stats']
        p_values = results['p_values']
        p_values_fdr = results['p_values_fdr']
        effect_sizes = results['effect_sizes']

        # 如果没有fdr显著点，跳过绘图
        if np.sum(p_values_fdr < 0.05) == 0:
            print(f'聚类 {cluster_id} 无FDR显著点，跳过绘图')
            continue
        
        points = np.arange(len(t_stats))
        
        # 显著性分类：0=不显著，1=仅原始显著，2=FDR显著
        sig_classes = np.zeros(len(p_values), dtype=int)
        sig_classes[p_values < 0.05] = 1
        sig_classes[p_values_fdr < 0.05] = 2  # 覆盖为FDR显著
        
        # 创建四个子图
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(
            4, 1, figsize=(15, 16),
            gridspec_kw={'height_ratios': [3, 3, 3, 1]}
        )
        
        main_title = f'Cluster {cluster_id} ({baseline_type} baseline)'
        
        # 1. t统计量
        ax1.plot(points, t_stats, 'b-', linewidth=1, alpha=0.7)
        ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax1.axhline(y=2, color='r', linestyle='--', alpha=0.5, label='t=±2')
        ax1.axhline(y=-2, color='r', linestyle='--', alpha=0.5)
        ax1.set_title(f'{main_title}: t-statistics')
        ax1.set_ylabel('t')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. -log10(p)
        log_p = -np.log10(p_values)
        log_p_fdr = -np.log10(p_values_fdr)
        ax2.plot(points, log_p, 'b-', linewidth=1, alpha=0.7, label='p')
        ax2.plot(points, log_p_fdr, 'r-', linewidth=1, alpha=0.7, label='FDR_p')
        ax2.axhline(y=-np.log10(0.05), color='k', linestyle='--', alpha=0.5, label='p=0.05')
        ax2.set_ylabel('-log10(p)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 效应量
        ax3.plot(points, effect_sizes, 'g-', linewidth=1, alpha=0.7)
        ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax3.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='(0.5)')
        ax3.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='large(0.8)')
        ax3.axhline(y=-0.5, color='orange', linestyle='--', alpha=0.5)
        ax3.axhline(y=-0.8, color='r', linestyle='--', alpha=0.5)
        ax3.set_ylabel('Cohen d')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 显著性分类矩阵
        # 颜色映射：0=白，1=黄，2=红
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(['white', 'yellow', 'red'])
        ax4.imshow(sig_classes[np.newaxis, :], aspect='auto', cmap=cmap, vmin=0, vmax=2)
        ax4.set_yticks([])
        ax4.set_xlabel('Fiber Points')
        ax4.set_title('Significance classes: white=ns  yellow=p<0.05  red=FDR<0.05')
        ax4.set_xlim(left=-0.5, right=len(sig_classes)-0.5)
        
        legend_patches = [
            Patch(facecolor='white', edgecolor='k', label='Not significant'),
            Patch(facecolor='yellow', edgecolor='k', label='Raw p<0.05'),
            Patch(facecolor='red', edgecolor='k', label='FDR significant')
        ]
        ax4.legend(handles=legend_patches, loc='upper right', ncol=3, frameon=True, fontsize=9)
        
        plt.tight_layout()
        
        fig_path = os.path.join(save_dir, f'cluster_{cluster_id}_ttest_analysis.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f'已保存聚类 {cluster_id} 的t检验分析图: {fig_path}')
    


def generate_cluster_ttest_summary(combined_data, ttest_results, baseline_type):
    """生成聚类t检验显著性摘要CSV，为不同基准线类型创建独立的文件"""
    
    # 创建基准线类型特定的保存目录
    save_dir = f'/data/mzx/Results2/ttest_figures_{baseline_type}'
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 生成聚类摘要统计CSV
    summary_data = []
    
    for cluster_id, results in ttest_results.items():
        p_values = results['p_values']
        p_values_fdr = results['p_values_fdr']
        t_stats = results['t_stats']
        effect_sizes = results['effect_sizes']
        
        # 计算显著点位数量
        sig_points_uncorrected = np.sum(p_values < 0.05)
        sig_points_fdr = np.sum(p_values_fdr < 0.05)
        
        # 找到最显著的点位
        valid_p_idx = ~np.isnan(p_values)
        if np.sum(valid_p_idx) > 0:
            min_p = np.min(p_values[valid_p_idx])
            min_p_idx = np.argmin(p_values[valid_p_idx])
            
            # 最显著点位的统计信息
            max_t = t_stats[valid_p_idx][min_p_idx]
            max_effect = effect_sizes[valid_p_idx][min_p_idx]
        else:
            min_p = np.nan
            max_t = np.nan
            max_effect = np.nan
        
        # 计算均值差异
        healthy_mean = np.nanmean(results['healthy_mean'])
        patient_mean = np.nanmean(results['patient_mean'])
        mean_difference = healthy_mean - patient_mean
        
        row_data = {
            'Cluster_ID': cluster_id,
            'Baseline_Type': baseline_type,
            'Significant_Points_Uncorrected': sig_points_uncorrected,
            'Significant_Points_FDR': sig_points_fdr,
            'Total_Points': len(p_values),
            'Proportion_Significant_Uncorrected': sig_points_uncorrected / len(p_values),
            'Proportion_Significant_FDR': sig_points_fdr / len(p_values),
            'Min_P_Value': min_p,
            'Max_T_Statistic': max_t,
            'Max_Effect_Size': max_effect,
            'Healthy_Mean': healthy_mean,
            'Patient_Mean': patient_mean,
            'Mean_Difference': mean_difference,
            'Has_Significant_Difference': 'Yes' if sig_points_fdr > 0 else 'No'
        }
        
        summary_data.append(row_data)
    
    # 创建数据框并保存为CSV
    if summary_data:
        df = pd.DataFrame(summary_data)
        df = df.sort_values('Significant_Points_FDR', ascending=False)
        
        csv_path = os.path.join(save_dir, f'cluster_ttest_summary_{baseline_type}.csv')
        df.to_csv(csv_path, index=False)
        print(f'聚类t检验摘要已保存到: {csv_path}')
        
        # 新增：筛选 FDR 显著点数 > 3 的聚类并保存
        df_over3 = df[df['Significant_Points_FDR'] > 3].copy()
        if not df_over3.empty:
            over3_path = os.path.join(save_dir, f'clusters_fdrsig_gt3_{baseline_type}.csv')
            df_over3[['Cluster_ID',
                      'Baseline_Type',
                      'Significant_Points_FDR',
                      'Total_Points',
                      'Proportion_Significant_FDR',
                      'Min_P_Value',
                      'Max_T_Statistic',
                      'Max_Effect_Size',
                      'Healthy_Mean',
                      'Patient_Mean',
                      'Mean_Difference']].to_csv(over3_path, index=False)
            print(f'FDR显著点数>3 的聚类列表已保存到: {over3_path}')
        else:
            print('无 FDR 显著点数 > 3 的聚类')
    
    # 2. 为每个聚类生成详细的点位t检验结果CSV
    for cluster_id, results in ttest_results.items():
        t_stats = results['t_stats']
        p_values = results['p_values']
        p_values_fdr = results['p_values_fdr']
        effect_sizes = results['effect_sizes']
        
        # 创建详细的数据框
        detailed_data = []
        
        for point_idx in range(len(t_stats)):
            # 判断显著性
            sig_uncorrected = False if np.isnan(p_values[point_idx]) else p_values[point_idx] < 0.05
            sig_fdr = False if np.isnan(p_values_fdr[point_idx]) else p_values_fdr[point_idx] < 0.05
            
            if sig_fdr:
                significance = 'FDR_Significant'
            elif sig_uncorrected:
                significance = 'Uncorrected_Significant'
            else:
                significance = 'Not_Significant'
            
            row = {
                'Cluster_ID': cluster_id,
                'Baseline_Type': baseline_type,
                'Point_Index': point_idx + 1,
                'T_Statistic': t_stats[point_idx],
                'P_Value': p_values[point_idx],
                'P_Value_FDR': p_values_fdr[point_idx],
                'Effect_Size': effect_sizes[point_idx],
                'Significance': significance,
                'Healthy_Mean': results['healthy_mean'][point_idx],
                'Patient_Mean': results['patient_mean'][point_idx],
                'Healthy_Std': results['healthy_std'][point_idx],
                'Patient_Std': results['patient_std'][point_idx]
            }
            
            detailed_data.append(row)
        
        # 创建数据框并保存为CSV
        df_detailed = pd.DataFrame(detailed_data)
        detailed_csv_path = os.path.join(save_dir, f'cluster_{cluster_id}_detailed_ttest_{baseline_type}.csv')
        df_detailed.to_csv(detailed_csv_path, index=False)
        print(f'聚类 {cluster_id} 的详细t检验结果已保存到: {detailed_csv_path}')
    
    # 3. 创建所有聚类的统一点位数据文件
    all_clusters_data = []
    
    for cluster_id, results in ttest_results.items():
        t_stats = results['t_stats']
        p_values = results['p_values']
        p_values_fdr = results['p_values_fdr']
        effect_sizes = results['effect_sizes']
        
        for point_idx in range(len(t_stats)):
            # 判断显著性
            sig_uncorrected = False if np.isnan(p_values[point_idx]) else p_values[point_idx] < 0.05
            sig_fdr = False if np.isnan(p_values_fdr[point_idx]) else p_values_fdr[point_idx] < 0.05
            
            if sig_fdr:
                significance = 'FDR_Significant'
            elif sig_uncorrected:
                significance = 'Uncorrected_Significant'
            else:
                significance = 'Not_Significant'
            
            row = {
                'Cluster_ID': cluster_id,
                'Baseline_Type': baseline_type,
                'Point_Index': point_idx + 1,
                'T_Statistic': t_stats[point_idx],
                'P_Value': p_values[point_idx],
                'P_Value_FDR': p_values_fdr[point_idx],
                'Effect_Size': effect_sizes[point_idx],
                'Significance': significance,
                'Healthy_Mean': results['healthy_mean'][point_idx],
                'Patient_Mean': results['patient_mean'][point_idx],
                'Mean_Difference': results['healthy_mean'][point_idx] - results['patient_mean'][point_idx]
            }
            
            all_clusters_data.append(row)
    
    # 保存所有聚类的统一数据
    if all_clusters_data:
        df_all = pd.DataFrame(all_clusters_data)
        all_csv_path = os.path.join(save_dir, f'all_clusters_point_ttest_{baseline_type}.csv')
        df_all.to_csv(all_csv_path, index=False)
        print(f'所有聚类的点位t检验数据已保存到: {all_csv_path}')


def generate_baseline_comparison_report(all_results):
    """生成不同基准线类型的比较报告"""
    
    save_dir = '/data/mzx/Results2/baseline_comparison'
    os.makedirs(save_dir, exist_ok=True)
    
    # 收集所有基准线类型的摘要数据
    comparison_data = []
    
    for baseline_type, results in all_results.items():
        ttest_results = results['ttest_results']
        
        for cluster_id, cluster_results in ttest_results.items():
            p_values_fdr = cluster_results['p_values_fdr']
            effect_sizes = cluster_results['effect_sizes']
            
            # 计算显著点位数量
            sig_points_fdr = np.sum(p_values_fdr < 0.05)
            total_points = len(p_values_fdr)
            
            # 计算最大效应量
            valid_effects = effect_sizes[~np.isnan(effect_sizes)]
            max_effect = np.max(np.abs(valid_effects)) if len(valid_effects) > 0 else 0
            
            comparison_data.append({
                'Baseline_Type': baseline_type,
                'Cluster_ID': cluster_id,
                'Significant_Points_FDR': sig_points_fdr,
                'Total_Points': total_points,
                'Proportion_Significant': sig_points_fdr / total_points if total_points > 0 else 0,
                'Max_Effect_Size': max_effect
            })
    
    # 创建比较数据框
    df_comparison = pd.DataFrame(comparison_data)
    
    # 保存比较结果
    comparison_csv_path = os.path.join(save_dir, 'baseline_comparison_summary.csv')
    df_comparison.to_csv(comparison_csv_path, index=False)
    
    # 生成透视表
    pivot_table = df_comparison.pivot_table(
        index='Cluster_ID', 
        columns='Baseline_Type', 
        values=['Proportion_Significant', 'Max_Effect_Size'],
        aggfunc='first'
    )
    
    pivot_csv_path = os.path.join(save_dir, 'baseline_comparison_pivot.csv')
    pivot_table.to_csv(pivot_csv_path)
    
    print(f'基准线比较报告已保存到: {save_dir}')
    print(f'摘要文件: {comparison_csv_path}')
    print(f'透视表文件: {pivot_csv_path}')


if __name__ == "__main__":
    # 分析所有基准线类型
    analyze_jacobian('all')
    
    # 或者分析特定基准线类型
    # analyze_jacobian('perpendicular')  # 垂直基准线
    # analyze_jacobian('lddmm')          # LDDMM迭代基准线
    # analyze_jacobian('straight')       # 直线基准线
    
