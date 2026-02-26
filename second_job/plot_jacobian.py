import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from collections import defaultdict
import argparse

def find_lddmm_dirs(base_dir, lddmm_path):
    """查找所有包含LDDMM结果的目录"""
    # 搜索所有包含LDDMM的目录
    lddmm_dirs = []
    
    # 获取基础目录下的所有类别目录
    category_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for category in category_dirs:
        category_path = os.path.join(base_dir, category)
        full_lddmm_path = os.path.join(category_path, lddmm_path)
        
        if os.path.exists(full_lddmm_path) and os.path.isdir(full_lddmm_path):
            lddmm_dirs.append(full_lddmm_path)
        else:
            print(f"警告：目录 {full_lddmm_path} 不存在或不是一个目录")
    
    print(f"找到 {len(lddmm_dirs)} 个LDDMM目录")
    return lddmm_dirs

def find_cluster_mat_files_from_lddmm(lddmm_dirs):
    """为每个LDDMM目录找到所有的聚类MAT文件"""
    # 按聚类组织所有MAT文件
    cluster_files = defaultdict(list)
    
    for lddmm_dir in lddmm_dirs:
        # 查找此LDDMM目录下的所有MAT文件，格式：10_16_cluster_1_baseline_lddmm_results.mat
        mat_files = glob.glob(os.path.join(lddmm_dir, "**/*baseline_lddmm_results.mat"), recursive=True)
        
        for mat_file in mat_files:
            # 从文件名提取聚类信息
            filename = os.path.basename(mat_file)
            # 移除 _baseline_lddmm_results.mat 后缀
            cluster_id = filename.replace('_baseline_lddmm_results.mat', '')
            
            # 添加到对应聚类的文件列表
            cluster_key = f"{cluster_id}"
            cluster_files[cluster_key].append(mat_file)
                
    # 打印找到的文件数量信息
    for cluster_key, files in cluster_files.items():
        print(f"聚类 {cluster_key}: 找到 {len(files)} 个MAT文件")
    
    return cluster_files

def find_cluster_mat_files_direct(base_dir):
    """直接在base_dir下查找所有MAT文件"""
    # 按聚类组织所有MAT文件
    cluster_files = defaultdict(list)
    
    # 直接查找base_dir下的所有MAT文件
    mat_files = glob.glob(os.path.join(base_dir, "**/*baseline_lddmm_results.mat"), recursive=True)
    
    print(f"在 {base_dir} 下找到 {len(mat_files)} 个MAT文件")
    
    for mat_file in mat_files:
        # 从文件名提取聚类信息
        filename = os.path.basename(mat_file)
        # 移除 _baseline_lddmm_results.mat 后缀
        cluster_id = filename.replace('_baseline_lddmm_results.mat', '')
        
        # 添加到对应聚类的文件列表
        cluster_key = f"{cluster_id}"
        cluster_files[cluster_key].append(mat_file)
            
    # 打印找到的文件数量信息
    for cluster_key, files in cluster_files.items():
        print(f"聚类 {cluster_key}: 找到 {len(files)} 个MAT文件")
    
    return cluster_files

def process_cluster_jacobians(cluster_files):
    """处理每个聚类的所有MAT文件，提取雅可比行列式数据"""
    cluster_jacobians = {}
    
    for cluster_key, files in cluster_files.items():
        print(f"处理聚类 {cluster_key}")
        
        all_jacobian_data = []
        person_info = []

        for file_path in files:
            try:
                # 加载MAT文件
                mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
                
                # 提取lddmm_results数据
                if 'lddmm_results' not in mat_data:
                    print(f"  警告：文件 {file_path} 中没有找到 lddmm_results")
                    continue
                
                lddmm_results = mat_data['lddmm_results']
                
                # 检查是否有subjects字段
                if not hasattr(lddmm_results, 'subjects'):
                    print(f"  警告：文件 {file_path} 中没有找到 subjects 字段")
                    continue
                
                subjects = lddmm_results.subjects
                
                # 获取所有subject的字段名
                subject_names = [name for name in dir(subjects) 
                               if not name.startswith('__') and not name.startswith('_')]
                
                print(f"  文件 {os.path.basename(file_path)} 包含 {len(subject_names)} 个被试")
                
                for subject_name in subject_names:
                    try:
                        subject_data = getattr(subjects, subject_name)
                        
                        # 提取subject信息
                        if hasattr(subject_data, 'subject_id'):
                            subject_id = subject_data.subject_id
                        else:
                            subject_id = subject_name
                        
                        # 提取subject类型（健康人或患者）
                        if hasattr(subject_data, 'subject_type'):
                            subject_type = subject_data.subject_type
                        else:
                            # 根据ID判断类型
                            if subject_id.startswith('HE'):
                                subject_type = 'healthy'
                            elif subject_id.startswith('DP') or subject_id.startswith('YAO'):
                                subject_type = 'patient'
                            else:
                                subject_type = 'unknown'
                        
                        # 提取雅可比行列式
                        if hasattr(subject_data, 'jacobian_det'):
                            jacobian_det = subject_data.jacobian_det
                            
                            # 确保jacobian_det是一维数组
                            if jacobian_det.ndim > 1:
                                jacobian_det = jacobian_det.flatten()
                            
                            # 添加到数据列表
                            all_jacobian_data.append(jacobian_det)
                            person_info.append({
                                'subject_id': subject_id,
                                'subject_type': subject_type,
                                'file_path': file_path,
                                'cluster_key': cluster_key
                            })
                            
                            print(f"    已提取 {subject_id} ({subject_type}) 的雅可比行列式数据，长度: {len(jacobian_det)}")
                        else:
                            print(f"    警告：{subject_id} 没有 jacobian_det 字段")
                    
                    except Exception as e:
                        print(f"    处理被试 {subject_name} 时出错: {str(e)}")
        
            except Exception as e:
                print(f"  处理文件 {file_path} 时出错: {str(e)}")
        
        # 保存该聚类的数据
        if all_jacobian_data:
            cluster_jacobians[cluster_key] = {
                'jacobian_data': all_jacobian_data,
                'person_info': person_info
            }
            print(f"  聚类 {cluster_key} 总共提取了 {len(all_jacobian_data)} 个被试的数据")
        else:
            print(f"  聚类 {cluster_key} 没有有效数据")
    
    return cluster_jacobians

def plot_cluster_jacobians(cluster_jacobians):
    """为每个聚类绘制雅可比行列式图"""
    for cluster_key, data in cluster_jacobians.items():
        if not data['jacobian_data']:
            print(f"聚类 {cluster_key} 没有数据，跳过")
            continue
        
        print(f"绘制聚类 {cluster_key} 的雅可比行列式图")
        
        # 获取雅可比行列式数据和人员信息
        all_jacobian_data = data['jacobian_data']
        person_info = data['person_info']
        
        # 确保所有数据具有相同的长度（如果不同，可能需要插值或截断）
        data_lengths = [len(jac) for jac in all_jacobian_data]
        if len(set(data_lengths)) > 1:
            print(f"警告：{cluster_key} 中的数据长度不一致，最小 {min(data_lengths)}，最大 {max(data_lengths)}")
            # 使用最小长度截断数据
            min_length = min(data_lengths)
            all_jacobian_data = [jac[:min_length] for jac in all_jacobian_data]
        
        # 分离健康人和患者数据
        healthy_data = []
        patient_data = []
        healthy_info = []
        patient_info = []
        
        for i, info in enumerate(person_info):
            if info['subject_type'] == 'healthy':
                healthy_data.append(all_jacobian_data[i])
                healthy_info.append(info)
            else:
                patient_data.append(all_jacobian_data[i])
                patient_info.append(info)
        
        # 创建图表
        plt.figure(figsize=(14, 10))
        
        # 将所有数据转换为numpy数组以便计算
        all_jacobian_array = np.array(all_jacobian_data)
        
        # 创建x轴坐标（表示流线上的点）
        x = np.arange(all_jacobian_array.shape[1])
        
        # 绘制健康人数据（鲜艳蓝色）
        if healthy_data:
            healthy_array = np.array(healthy_data)
            for i, jac in enumerate(healthy_array):
                info = healthy_info[i]
                label = f"Healthy {info['subject_id']}" if i == 0 else ""
                plt.plot(x, jac, '-', color='#0066FF', alpha=0.6, linewidth=1.5, 
                        label=label if i == 0 else "")
        
        # 绘制患者数据（鲜艳橙色）
        if patient_data:
            patient_array = np.array(patient_data)
            for i, jac in enumerate(patient_array):
                info = patient_info[i]
                label = f"Patient {info['subject_id']}" if i == 0 else ""
                plt.plot(x, jac, '-', color='#FF6600', alpha=0.6, linewidth=1.5,
                        label=label if i == 0 else "")
        
        # 计算并绘制平均值
        if healthy_data:
            healthy_mean = np.mean(healthy_array, axis=0)
            plt.plot(x, healthy_mean, '-', color='#003399', linewidth=3, 
                    label=f'Healthy Mean (n={len(healthy_data)})')
        
        if patient_data:
            patient_mean = np.mean(patient_array, axis=0)
            plt.plot(x, patient_mean, '-', color='#CC3300', linewidth=3,
                    label=f'Patient Mean (n={len(patient_data)})')
        
        # 计算总体平均值和标准差
        mean_jacobian = np.mean(all_jacobian_array, axis=0)
        std_jacobian = np.std(all_jacobian_array, axis=0)
        
        # 绘制总体平均曲线和标准差区域
        plt.fill_between(x, mean_jacobian - std_jacobian, mean_jacobian + std_jacobian, 
                         color='lightgray', alpha=0.3, label='Overall ±1 SD')
        plt.plot(x, mean_jacobian, '-', color='black', label=f'Overall Mean (n={len(all_jacobian_data)})', 
                linewidth=2, linestyle='--')
        
        # 添加图表元素
        plt.axhline(y=1.0, color='#9933FF', linestyle='--', alpha=0.7, label='Reference Line (y=1)')
        plt.title(f"Jacobian Determinant - {cluster_key}\nHealthy: {len(healthy_data)} subjects, Patients: {len(patient_data)} subjects", 
                 fontsize=16)
        plt.xlabel("Point Index along Fiber", fontsize=14)
        plt.ylabel("Jacobian Determinant Value", fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # 设置图例
        plt.legend(loc='upper right', fontsize=12)
        
        # 设置坐标轴
        plt.xticks(x[::max(1, len(x)//10)], rotation=45 if len(x) > 20 else 0)
        
        plt.tight_layout()
        
        # 保存图表
        if person_info:
            output_dir = os.path.dirname(person_info[0]['file_path'])
            output_file = os.path.join(output_dir, f"jacobian_plot_{cluster_key}.png")
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"已保存 {cluster_key} 的雅可比行列式图到 {output_file}")
        
        plt.close()

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='绘制LDDMM雅可比行列式图表')
    
    parser.add_argument('--base_dir', 
                       type=str, 
                       default='/data/mzx/Results2/clusters/',
                       help='基础目录路径 (默认: /data/mzx/Results2/clusters/)')
    
    parser.add_argument('--lddmm_path', 
                       type=str, 
                       default='LDDMM_Registrate',
                       help='LDDMM子目录名称 (默认: LDDMM_Registrate)')
    
    parser.add_argument('--search_mode', 
                       type=str, 
                       choices=['hierarchical', 'direct'],
                       default='hierarchical',
                       help='搜索模式:\n'
                            '  hierarchical: 在base_dir的子目录中查找lddmm_path，然后查找MAT文件\n'
                            '  direct: 直接在base_dir下递归查找所有MAT文件')
    
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_arguments()
    
    print(f"运行参数:")
    print(f"  base_dir: {args.base_dir}")
    print(f"  lddmm_path: {args.lddmm_path}")
    print(f"  search_mode: {args.search_mode}")
    print("-" * 50)
    
    # 检查基础目录是否存在
    if not os.path.exists(args.base_dir):
        print(f"错误：基础目录 {args.base_dir} 不存在")
        return
    
    # 根据搜索模式查找MAT文件
    if args.search_mode == 'hierarchical':
        print("使用层次搜索模式：查找子目录中的LDDMM目录")
        # 查找所有LDDMM目录
        lddmm_dirs = find_lddmm_dirs(args.base_dir, args.lddmm_path)
        
        if not lddmm_dirs:
            print("未找到任何LDDMM目录")
            return
        
        # 查找每个聚类的MAT文件
        cluster_files = find_cluster_mat_files_from_lddmm(lddmm_dirs)
        
    else:  # direct mode
        print("使用直接搜索模式：直接查找所有MAT文件")
        # 直接查找MAT文件
        cluster_files = find_cluster_mat_files_direct(args.base_dir)
    
    if not cluster_files:
        print("未找到任何MAT文件")
        return
    
    # 处理每个聚类的雅可比行列式数据
    print("-" * 50)
    cluster_jacobians = process_cluster_jacobians(cluster_files)
    
    # 检查是否有数据
    if not cluster_jacobians:
        print("未找到任何有效数据")
        return
    
    # 绘制雅可比行列式图
    print("-" * 50)
    plot_cluster_jacobians(cluster_jacobians)
    
    print("所有雅可比行列式图表已保存完成")

if __name__ == "__main__":
    main()


# 运行方式：
# 默认使用
# python plot_jacobian.py
# 指定基础目录：
# python plot_jacobian.py --base_dir /path/to/your/data
# 指定 LDDMM 子目录名：
# python plot_jacobian.py --lddmm_path MyLDDMM_Results
# 使用直接搜索模式：
# python plot_jacobian.py --search_mode direct --base_dir /path/to/mat/files
# python plot_jacobian.py --search_mode direct --base_dir /data/mzx/Results2/clusters/6_7/LDDMM_Registrate_centroid_straight/cluster_8/
# python plot_jacobian.py \
#     --base_dir /data/mzx/Results2/clusters/ \
#     --lddmm_path LDDMM_Registrate \
#     --search_mode hierarchical