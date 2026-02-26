import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from collections import defaultdict

def find_lddmm_dirs(base_dir):
    """查找所有包含LDDMM结果的目录"""
    lddmm_dirs = []
    
    # 获取基础目录下的所有类别目录
    category_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for category in category_dirs:
        category_path = os.path.join(base_dir, category)
        lddmm_path = os.path.join(category_path, 'LDDMM_Registrate_centroid_straight')  # 修改目录名
        
        if os.path.exists(lddmm_path) and os.path.isdir(lddmm_path):
            lddmm_dirs.append(lddmm_path)
            print(f"找到LDDMM目录: {lddmm_path}")
    
    print(f"找到 {len(lddmm_dirs)} 个LDDMM目录")
    return lddmm_dirs

def find_cluster_mat_files(lddmm_dirs):
    """为每个LDDMM目录找到所有的聚类MAT文件"""
    cluster_files = defaultdict(list)
    
    for lddmm_dir in lddmm_dirs:
        # 查找此LDDMM目录下的所有MAT文件，格式：*_baseline_lddmm_results.mat
        mat_files = glob.glob(os.path.join(lddmm_dir, "**/*baseline_lddmm_results.mat"))
        
        for mat_file in mat_files:
            # 从文件名提取聚类信息
            filename = os.path.basename(mat_file)
            # 移除 _baseline_lddmm_results.mat 后缀
            cluster_id = filename.replace('_baseline_lddmm_results.mat', '')
            
            # 添加到对应聚类的文件列表
            cluster_key = f"{os.path.basename(os.path.dirname(lddmm_dir))}_{cluster_id}"
            cluster_files[cluster_key].append(mat_file)
                
    # 打印找到的文件数量信息
    for cluster_key, files in cluster_files.items():
        print(f"聚类 {cluster_key}: 找到 {len(files)} 个MAT文件")
    
    return cluster_files

def process_cluster_momenta(cluster_files):
    """处理每个聚类的所有MAT文件，提取动量向量数据"""
    cluster_momenta = {}
    
    for cluster_key, files in cluster_files.items():
        print(f"处理聚类 {cluster_key} 的 {len(files)} 个文件...")
        
        all_momenta_data = []
        all_momenta_x = []  # X分量
        all_momenta_y = []  # Y分量
        all_momenta_z = []  # Z分量
        all_momenta_norm = []  # 范数
        person_info = []
        
        for file_path in files:
            try:
                # 加载MAT文件
                mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
                
                # 检查数据完整性
                if 'lddmm_results' not in mat_data:
                    print(f"  警告: {os.path.basename(file_path)} - 文件不包含lddmm_results字段")
                    continue
                
                lddmm_results = mat_data['lddmm_results']
                
                if not hasattr(lddmm_results, 'subjects'):
                    print(f"  警告: {os.path.basename(file_path)} - 没有subjects字段")
                    continue
                
                subjects = lddmm_results.subjects
                
                # 获取所有subject的字段名
                subject_names = [name for name in dir(subjects) 
                               if not name.startswith('__') and not name.startswith('_')]
                
                print(f"  文件 {os.path.basename(file_path)} 包含 {len(subject_names)} 个被试")
                
                # 遍历每个被试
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
                        
                        # 检查是否有momenta字段
                        if not hasattr(subject_data, 'momenta'):
                            print(f"    警告: {subject_id} 没有momenta字段")
                            continue
                        
                        # 提取动量向量数据
                        momenta = subject_data.momenta
                        
                        # 确保momenta是二维数组 [n_points, 3]
                        if momenta.ndim == 1:
                            momenta = momenta.reshape(-1, 3)
                        
                        # 计算动量向量的范数（欧几里得范数）
                        momenta_norm = np.sqrt(np.sum(momenta**2, axis=1))
                        
                        # 分离各个维度的动量
                        momenta_x = momenta[:, 0]
                        momenta_y = momenta[:, 1]
                        momenta_z = momenta[:, 2]
                        
                        # 添加到数据列表
                        all_momenta_data.append(momenta)
                        all_momenta_x.append(momenta_x)
                        all_momenta_y.append(momenta_y)
                        all_momenta_z.append(momenta_z)
                        all_momenta_norm.append(momenta_norm)
                        
                        person_info.append({
                            'subject_id': subject_id,
                            'subject_type': subject_type,
                            'file_path': file_path,
                            'cluster_key': cluster_key
                        })
                        
                        print(f"    已提取 {subject_id} ({subject_type}) 的动量向量数据，长度: {len(momenta_norm)}")
                        
                    except Exception as e:
                        print(f"    处理被试 {subject_name} 时出错: {str(e)}")
                
            except Exception as e:
                print(f"  错误: 处理 {file_path} 时发生错误: {str(e)}")
        
        # 保存该聚类的数据
        if all_momenta_data:
            cluster_momenta[cluster_key] = {
                'momenta_data': all_momenta_data,
                'momenta_x': all_momenta_x,
                'momenta_y': all_momenta_y,
                'momenta_z': all_momenta_z,
                'momenta_norm': all_momenta_norm,
                'person_info': person_info
            }
            print(f"  聚类 {cluster_key} 总共提取了 {len(all_momenta_data)} 个被试的数据")
        else:
            print(f"  聚类 {cluster_key} 没有有效数据")
    
    return cluster_momenta

def plot_cluster_momenta(cluster_momenta):
    """为每个聚类绘制动量向量图"""
    for cluster_key, data in cluster_momenta.items():
        if not data['momenta_data']:
            print(f"聚类 {cluster_key} 没有数据，跳过")
            continue
        
        print(f"绘制聚类 {cluster_key} 的动量向量图")
        
        # 获取动量向量数据和人员信息
        all_momenta_norm = data['momenta_norm']
        person_info = data['person_info']
        
        # 获取X、Y、Z分量的数据
        all_momenta_x = data['momenta_x']
        all_momenta_y = data['momenta_y']
        all_momenta_z = data['momenta_z']
        
        # 确保所有数据具有相同的长度
        data_lengths = [len(m) for m in all_momenta_norm]
        if len(set(data_lengths)) > 1:
            print(f"警告：{cluster_key} 中的数据长度不一致，最小 {min(data_lengths)}，最大 {max(data_lengths)}")
            # 使用最小长度截断数据
            min_length = min(data_lengths)
            all_momenta_norm = [m[:min_length] for m in all_momenta_norm]
            all_momenta_x = [m[:min_length] for m in all_momenta_x]
            all_momenta_y = [m[:min_length] for m in all_momenta_y]
            all_momenta_z = [m[:min_length] for m in all_momenta_z]
        
        # 分离健康人和患者数据
        healthy_norm = []
        patient_norm = []
        healthy_x = []
        patient_x = []
        healthy_y = []
        patient_y = []
        healthy_z = []
        patient_z = []
        healthy_info = []
        patient_info = []
        
        for i, info in enumerate(person_info):
            if info['subject_type'] == 'healthy':
                healthy_norm.append(all_momenta_norm[i])
                healthy_x.append(all_momenta_x[i])
                healthy_y.append(all_momenta_y[i])
                healthy_z.append(all_momenta_z[i])
                healthy_info.append(info)
            else:
                patient_norm.append(all_momenta_norm[i])
                patient_x.append(all_momenta_x[i])
                patient_y.append(all_momenta_y[i])
                patient_z.append(all_momenta_z[i])
                patient_info.append(info)
        
        # 创建四个子图：范数、X分量、Y分量、Z分量
        fig, axs = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f"Momenta Vectors - {cluster_key}\nHealthy: {len(healthy_norm)} subjects, Patients: {len(patient_norm)} subjects", 
                     fontsize=18)
        
        # 将数据转换为numpy数组
        all_momenta_norm_array = np.array(all_momenta_norm)
        all_momenta_x_array = np.array(all_momenta_x)
        all_momenta_y_array = np.array(all_momenta_y)
        all_momenta_z_array = np.array(all_momenta_z)
        
        # 创建x轴坐标（表示流线上的点）
        x = np.arange(all_momenta_norm_array.shape[1])
        
        # 定义颜色
        healthy_color = '#0066FF'  # 鲜艳蓝色
        patient_color = '#FF3366'  # 鲜艳红色
        healthy_mean_color = '#003399'  # 深蓝色
        patient_mean_color = '#CC1122'  # 深红色
        patient_z_color = '#FF6600'  # 橙色
        
        # 1. 绘制范数图 (左上)
        ax = axs[0, 0]
        
        # 绘制健康人数据
        if healthy_norm:
            healthy_norm_array = np.array(healthy_norm)
            for i, norm in enumerate(healthy_norm_array):
                info = healthy_info[i]
                label = f"Healthy {info['subject_id']}" if i == 0 else ""
                ax.plot(x, norm, '-', color=healthy_color, alpha=0.6, linewidth=1.5,
                       label=label if i == 0 else "")
        
        # 绘制患者数据
        if patient_norm:
            patient_norm_array = np.array(patient_norm)
            for i, norm in enumerate(patient_norm_array):
                info = patient_info[i]
                label = f"Patient {info['subject_id']}" if i == 0 else ""
                ax.plot(x, norm, '-', color=patient_color, alpha=0.6, linewidth=1.5,
                       label=label if i == 0 else "")
        
        # 计算并绘制平均值
        if healthy_norm:
            healthy_mean = np.mean(healthy_norm_array, axis=0)
            ax.plot(x, healthy_mean, '-', color=healthy_mean_color, linewidth=3,
                   label=f'Healthy Mean (n={len(healthy_norm)})')
        
        if patient_norm:
            patient_mean = np.mean(patient_norm_array, axis=0)
            ax.plot(x, patient_mean, '-', color=patient_mean_color, linewidth=3,
                   label=f'Patient Mean (n={len(patient_norm)})')
        
        # 绘制总体平均曲线和标准差区域
        mean_norm = np.mean(all_momenta_norm_array, axis=0)
        std_norm = np.std(all_momenta_norm_array, axis=0)
        ax.fill_between(x, mean_norm - std_norm, mean_norm + std_norm,
                       color='lightgray', alpha=0.3, label='Overall ±1 SD')
        ax.plot(x, mean_norm, '-', color='black', label=f'Overall Mean (n={len(all_momenta_norm)})',
               linewidth=2, linestyle='--')
        
        ax.set_title("Momenta Vector Magnitude", fontsize=14)
        ax.set_xlabel("Point Index along Fiber", fontsize=12)
        ax.set_ylabel("Magnitude Value", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        
        # 2. 绘制X分量图 (右上)
        ax = axs[0, 1]
        
        # 绘制健康人X分量数据
        if healthy_x:
            healthy_x_array = np.array(healthy_x)
            for i, x_comp in enumerate(healthy_x_array):
                ax.plot(x, x_comp, '-', color=healthy_color, alpha=0.6, linewidth=1.5)
        
        # 绘制患者X分量数据
        if patient_x:
            patient_x_array = np.array(patient_x)
            for i, x_comp in enumerate(patient_x_array):
                ax.plot(x, x_comp, '-', color=patient_color, alpha=0.6, linewidth=1.5)
        
        # 计算并绘制X分量平均值
        if healthy_x:
            healthy_x_mean = np.mean(healthy_x_array, axis=0)
            ax.plot(x, healthy_x_mean, '-', color=healthy_mean_color, linewidth=3,
                   label=f'Healthy Mean (n={len(healthy_x)})')
        
        if patient_x:
            patient_x_mean = np.mean(patient_x_array, axis=0)
            ax.plot(x, patient_x_mean, '-', color=patient_mean_color, linewidth=3,
                   label=f'Patient Mean (n={len(patient_x)})')
        
        # 绘制总体平均曲线和标准差区域
        mean_x = np.mean(all_momenta_x_array, axis=0)
        std_x = np.std(all_momenta_x_array, axis=0)
        ax.fill_between(x, mean_x - std_x, mean_x + std_x,
                       color='lightgray', alpha=0.3, label='Overall ±1 SD')
        ax.plot(x, mean_x, '-', color='black', label=f'Overall Mean (n={len(all_momenta_x)})',
               linewidth=2, linestyle='--')
        
        ax.set_title("Momenta Vector X Component", fontsize=14)
        ax.set_xlabel("Point Index along Fiber", fontsize=12)
        ax.set_ylabel("X Component Value", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        
        # 3. 绘制Y分量图 (左下)
        ax = axs[1, 0]
        
        # 绘制健康人Y分量数据
        if healthy_y:
            healthy_y_array = np.array(healthy_y)
            for i, y_comp in enumerate(healthy_y_array):
                ax.plot(x, y_comp, '-', color=healthy_color, alpha=0.6, linewidth=1.5)
        
        # 绘制患者Y分量数据
        if patient_y:
            patient_y_array = np.array(patient_y)
            for i, y_comp in enumerate(patient_y_array):
                ax.plot(x, y_comp, '-', color=patient_color, alpha=0.6, linewidth=1.5)
        
        # 计算并绘制Y分量平均值
        if healthy_y:
            healthy_y_mean = np.mean(healthy_y_array, axis=0)
            ax.plot(x, healthy_y_mean, '-', color=healthy_mean_color, linewidth=3,
                   label=f'Healthy Mean (n={len(healthy_y)})')
        
        if patient_y:
            patient_y_mean = np.mean(patient_y_array, axis=0)
            ax.plot(x, patient_y_mean, '-', color=patient_mean_color, linewidth=3,
                   label=f'Patient Mean (n={len(patient_y)})')
        
        # 绘制总体平均曲线和标准差区域
        mean_y = np.mean(all_momenta_y_array, axis=0)
        std_y = np.std(all_momenta_y_array, axis=0)
        ax.fill_between(x, mean_y - std_y, mean_y + std_y,
                       color='lightgray', alpha=0.3, label='Overall ±1 SD')
        ax.plot(x, mean_y, '-', color='black', label=f'Overall Mean (n={len(all_momenta_y)})',
               linewidth=2, linestyle='--')
        
        ax.set_title("Momenta Vector Y Component", fontsize=14)
        ax.set_xlabel("Point Index along Fiber", fontsize=12)
        ax.set_ylabel("Y Component Value", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        
        # 4. 绘制Z分量图 (右下)
        ax = axs[1, 1]
        
        # 绘制健康人Z分量数据
        if healthy_z:
            healthy_z_array = np.array(healthy_z)
            for i, z_comp in enumerate(healthy_z_array):
                ax.plot(x, z_comp, '-', color=healthy_color, alpha=0.6, linewidth=1.5)
        
        # 绘制患者Z分量数据
        if patient_z:
            patient_z_array = np.array(patient_z)
            for i, z_comp in enumerate(patient_z_array):
                ax.plot(x, z_comp, '-', color=patient_color, alpha=0.6, linewidth=1.5)
        
        # 计算并绘制Z分量平均值
        if healthy_z:
            healthy_z_mean = np.mean(healthy_z_array, axis=0)
            ax.plot(x, healthy_z_mean, '-', color=healthy_mean_color, linewidth=3,
                   label=f'Healthy Mean (n={len(healthy_z)})')
        
        if patient_z:
            patient_z_mean = np.mean(patient_z_array, axis=0)
            ax.plot(x, patient_z_mean, '-', color=patient_z_color, linewidth=3,
                   label=f'Patient Mean (n={len(patient_z)})')
        
        # 绘制总体平均曲线和标准差区域
        mean_z = np.mean(all_momenta_z_array, axis=0)
        std_z = np.std(all_momenta_z_array, axis=0)
        ax.fill_between(x, mean_z - std_z, mean_z + std_z,
                       color='lightgray', alpha=0.3, label='Overall ±1 SD')
        ax.plot(x, mean_z, '-', color='black', label=f'Overall Mean (n={len(all_momenta_z)})',
               linewidth=2, linestyle='--')
        
        ax.set_title("Momenta Vector Z Component", fontsize=14)
        ax.set_xlabel("Point Index along Fiber", fontsize=12)
        ax.set_ylabel("Z Component Value", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        
        # 设置坐标轴
        for ax in axs.flat:
            ax.set_xticks(x[::max(1, len(x)//10)])
            if len(x) > 20:
                ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # 保存图表
        if person_info:
            output_dir = os.path.dirname(person_info[0]['file_path'])
            output_file = os.path.join(output_dir, f"momenta_plot_{cluster_key}.png")
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"已保存 {cluster_key} 的动量向量图到 {output_file}")
        
        plt.close()

def main():
    # 设置基础目录
    base_dir = '/data/mzx/Results2/clusters/'  # 修改为新的路径
    
    # 查找所有LDDMM目录
    lddmm_dirs = find_lddmm_dirs(base_dir)
    
    if not lddmm_dirs:
        print("未找到任何LDDMM目录")
        return
    
    # 查找每个聚类的MAT文件
    cluster_files = find_cluster_mat_files(lddmm_dirs)
    
    if not cluster_files:
        print("未找到任何MAT文件")
        return
    
    # 处理每个聚类的动量向量数据
    cluster_momenta = process_cluster_momenta(cluster_files)
    
    # 检查是否有数据
    if not cluster_momenta:
        print("未找到任何有效数据")
        return
    
    # 绘制动量向量图
    plot_cluster_momenta(cluster_momenta)
    
    print("所有动量向量图表已保存完成")

if __name__ == "__main__":
    main()