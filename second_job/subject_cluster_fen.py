####################
# 根据labels.csv文件将每个小类别的纤维按人分组保存为trk文件，并使用FBC清洗
import os
import pandas as pd
import numpy as np
from dipy.io.streamline import load_trk, save_trk
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.tracking.streamline import Streamlines
from dipy.tracking.fbcmeasures import FBCMeasures
from dipy.denoise.enhancement_kernel import EnhancementKernel
import matplotlib.pyplot as plt
import concurrent.futures
import time
from tqdm import tqdm  # 添加进度条支持
import sys
from functools import lru_cache
clean_streamlines_with_fbc_gpu = None
is_gpu_available = None
import torch.multiprocessing as mp


@lru_cache(maxsize=8)
def get_enhancement_kernel(D33=0.8, D44=0.02, t=0.5):
    """缓存 EnhancementKernel，避免重复构建 LUT（较耗时）。"""
    return EnhancementKernel(D33, D44, t)


def clean_streamlines_with_fbc(streamlines_input, verbose=False,
                               fbc_num_threads=None,
                               compress_tol=1.0, max_points=32,
                               kernel_params=(0.8, 0.02, 0.5)):
    """
    使用FBC (Fiber to Bundle Coherence)方法清洗纤维流线，
    增加了长度过滤、压缩/降采样、内核缓存和线程协调。
    
    参数:
        streamlines_input: 输入的纤维流线
        verbose: 是否显示详细信息
        fbc_num_threads: FBC OpenMP 线程数（None 使用默认）
        compress_tol: 压缩公差（mm），None 表示不压缩
        max_points: 每条流线最多点数，None 表示不限制
        kernel_params: (D33, D44, t)
        
    返回:
        cleaned_streamlines: 清洗后的流线
    """
    if len(streamlines_input) <= 3:
        # 如果流线太少，FBC可能无法有效工作，返回原始流线
        if verbose:
            print(f"流线数量太少 ({len(streamlines_input)}个)，跳过FBC清洗")
        return streamlines_input
    
    # 去掉长度过短的纤维
    streamlines_input = [sl for sl in streamlines_input if len(sl) >= 13]
    if len(streamlines_input) == 0:
        return []
    
    try:
        # 将输入转换为Streamlines对象
        streamlines_for_fbc = Streamlines(streamlines_input)
        
        # 分析原始流线的长度分布
        lengths = np.array([len(sl) for sl in streamlines_for_fbc])
        median_length = np.median(lengths)
        min_length = np.min(lengths)
        max_length = np.max(lengths)
        
        if verbose:
            print(f"压缩后长度统计: 最小={min_length}, 中位数={median_length}, 最大={max_length}")
        
        # 设置FBC参数 - 优化版本
        # 复用内核（缓存），减少 LUT 构建开销
        D33_2, D44_2, t_2 = kernel_params
        k2 = get_enhancement_kernel(D33_2, D44_2, t_2)
        
        # 初始化FBC测量对象
        fbc_measures2 = FBCMeasures(streamlines_for_fbc, k2, num_threads=fbc_num_threads)
        
        # 使用numpy的errstate上下文管理器忽略除零警告
        with np.errstate(divide='ignore', invalid='ignore'):
            # 调低阈值，提高emphasis参数
            fbc_sl_thres2, _, _ = fbc_measures2.get_points_rfbc_thresholded(
                0.2, emphasis=0.05, verbose=False)  # 降低阈值，提高emphasis
        
        # 检查结果是否有效
        if len(fbc_sl_thres2) == 0:
            if verbose:
                print("FBC清洗后没有剩余流线，返回原始流线")
            return streamlines_input
            
        # 检查结果是否包含NaN或无穷大
        has_invalid = False
        for sl in fbc_sl_thres2:
            if np.any(np.isnan(sl)) or np.any(np.isinf(sl)):
                has_invalid = True
                break
                
        if has_invalid:
            if verbose:
                print("FBC清洗结果包含无效值，返回原始流线")
            return streamlines_input
        
        # 分析清洗后流线的长度分布
        cleaned_lengths = np.array([len(sl) for sl in fbc_sl_thres2])
        
        # 计算长度阈值 - 根据原始流线的长度分布确定
        length_threshold = max(10, min_length * 0.7)  # 设置最小长度阈值
        
        # 根据长度阈值过滤流线 - 保留一定比例的长流线
        filtered_streamlines = []
        long_streamlines = []
        
        for sl in fbc_sl_thres2:
            if len(sl) >= length_threshold:
                filtered_streamlines.append(sl)
                if len(sl) >= median_length:
                    long_streamlines.append(sl)
        
        # 如果过滤后剩余的流线太少，考虑降低阈值或返回原始流线
        if len(filtered_streamlines) < max(3, 0.1 * len(streamlines_input)):
            if verbose:
                print(f"长度过滤后剩余流线过少 ({len(filtered_streamlines)}个)，降低长度阈值")
            # 降低阈值重新过滤
            filtered_streamlines, _, _ = fbc_measures2.get_points_rfbc_thresholded(
                0.1, emphasis=0.1, verbose=False)  # 降低阈值，提高emphasis
             
        
        if len(filtered_streamlines) == 0:
            if verbose:
                print("过滤后没有剩余流线，返回原始流线")
            return streamlines_input
        
        if verbose:
            avg_len_before = np.mean(lengths)
            avg_len_after = np.mean([len(sl) for sl in filtered_streamlines])
            print(f"清洗前后流线数量: {len(streamlines_input)} -> {len(filtered_streamlines)}")
            print(f"清洗前后平均长度: {avg_len_before:.1f} -> {avg_len_after:.1f}")
        
        # 返回最终清洗后的流线
        return filtered_streamlines
        
    except Exception as e:
        print(f"FBC清洗过程中出错: {e}")
    return streamlines_input  # 出错时返回压缩前（或压缩后）流线

# 若顶部的直接导入失败，则在此处进行动态导入与回退封装
if clean_streamlines_with_fbc_gpu is None or is_gpu_available is None:
    try:
        import importlib
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        if cur_dir not in sys.path:
            sys.path.append(cur_dir)
        # print("[FBC] 正在尝试加载 GPU 加速模块 FBCMeasures_GPU ...")
        FBCGPU = importlib.import_module("FBCMeasures_GPU")
        clean_streamlines_with_fbc_gpu = FBCGPU.clean_streamlines_with_fbc
        is_gpu_available = FBCGPU.is_gpu_available
        # 测试一次可用性
        gpu_ok = False
        try:
            gpu_ok = bool(is_gpu_available())
        except Exception as _e:
            print(f"[FBC] GPU 可用性检测出错: {_e}")
        # if gpu_ok:
        #     print("[FBC] 成功加载 GPU 模块，已启用 GPU 加速清洗。")
        # else:
        #     print("[FBC] GPU 模块已加载，但当前检测为不可用，将在调用时回退到 CPU。")
    except Exception as e:
        print(f"[FBC] 加载 GPU 模块失败，回退到 CPU 版本: {e}")
        def is_gpu_available():
            return False
        def clean_streamlines_with_fbc_gpu(*args, **kwargs):
            if kwargs.get("use_gpu", False):
                print("[FBC] 警告: 请求使用 GPU，但未成功加载，使用 CPU 清洗。")
            kwargs.pop("use_gpu", None)
            return clean_streamlines_with_fbc(*args, **kwargs)

def process_single_csv(csv_file_info, trk_base_dir, subject_column='MATLAB_Label', 
              cluster_column='Cluster_Label', apply_fbc=True,
              fbc_num_threads=None, compress_tol=1.0, max_points=32,
              kernel_params=(0.8, 0.02, 0.5), use_gpu=False):
    """
    处理单个CSV文件的函数，适用于并行处理
    
    参数:
        csv_file_info: 包含CSV文件路径和父目录的元组 (subdir, labels_csv_path)
        trk_base_dir: 包含原始trk文件的基础目录
        subject_column: labels.csv中表示人的列名
        cluster_column: labels.csv中表示小类别的列名
        apply_fbc: 是否应用FBC清洗
    fbc_num_threads: FBC OpenMP 线程数
    compress_tol/max_points/kernel_params: 传递至 FBC 清洗
        
    返回:
        处理结果信息
    """
    subdir, labels_csv_path = csv_file_info
    try:
        # print(f"正在处理: {labels_csv_path}")
        
        # 读取labels.csv
        labels_df = pd.read_csv(labels_csv_path)

        # 确认流线索引列，保证索引严格对应 all_streamlines 的顺序
        potential_index_cols = [
            col for col in labels_df.columns
            if col.lower() in {"streamline_index", "index", "unnamed: 0"}
        ]

        if potential_index_cols:
            index_col = potential_index_cols[0]
            labels_df = labels_df.set_index(index_col, drop=True)
            try:
                labels_df.index = labels_df.index.astype(int)
            except Exception:
                raise ValueError(
                    f"无法将 {index_col} 转换为整数索引，请检查 {labels_csv_path}"
                )
        else:
            labels_df = labels_df.reset_index(drop=True)
        
        # 确保需要的列存在
        if subject_column not in labels_df.columns:
            return f"错误: 找不到列 '{subject_column}' 在 {labels_csv_path}"
        
        if cluster_column not in labels_df.columns:
            return f"错误: 找不到列 '{cluster_column}' 在 {labels_csv_path}"

        # 定位到对应的trk文件
        trk_category = os.path.basename(os.path.dirname(labels_csv_path))
        trk_file_path = os.path.join(trk_base_dir, f"{trk_category}.trk")

        # 加载对应的大类trk文件
        if not os.path.exists(trk_file_path):
            return f"找不到对应的trk文件: {trk_file_path}"

        # 加载TRK文件时禁用边界检查
        sft = load_trk(trk_file_path, reference="same", bbox_valid_check=False)
        all_streamlines = sft.streamlines
        
        # 创建输出目录
        output_dir = os.path.join(subdir, 'subject_clustered_trks')
        os.makedirs(output_dir, exist_ok=True)
        
        # 如果应用FBC，创建FBC结果目录
        if apply_fbc:
            fbc_output_dir = os.path.join(subdir, 'fbc_cleaned_trks')
            os.makedirs(fbc_output_dir, exist_ok=True)
        
        # 按小类别和人分组
        for cluster_label, cluster_group in labels_df.groupby(cluster_column):
            # 为该小类创建子目录
            cluster_dir = os.path.join(output_dir, f"cluster_{cluster_label}")
            os.makedirs(cluster_dir, exist_ok=True)
            
            # 如果应用FBC，为清洗后结果创建子目录
            if apply_fbc:
                fbc_cluster_dir = os.path.join(fbc_output_dir, f"cluster_{cluster_label}")
                os.makedirs(fbc_cluster_dir, exist_ok=True)

            # 聚类级别的总汇流线
            cluster_raw_streamlines = []
            cluster_clean_streamlines = []
            
            # 直接按subject_column分组
            for subject_id, subject_group in cluster_group.groupby(subject_column):
                # 获取该人在该小类中的纤维索引
                subject_indices = list(subject_group.index)

                try:
                    subject_indices = [int(idx) for idx in subject_indices]
                except Exception:
                    raise ValueError(
                        f"{labels_csv_path} 中 cluster={cluster_label}, subject={subject_id} 的索引存在非整数，无法匹配TRK流线"
                    )
                
                # 根据索引提取对应的流线
                subject_streamlines = [all_streamlines[idx] for idx in subject_indices]
                
                if not subject_streamlines:
                    continue
                
                # 创建新的StatefulTractogram并保存原始流线
                subject_sft = StatefulTractogram.from_sft(subject_streamlines, sft)
                
                # 保存为该人在该小类的trk文件
                output_trk_path = os.path.join(cluster_dir, f"{subject_id}.trk")
                save_trk(subject_sft, output_trk_path, bbox_valid_check=False)

                cluster_raw_streamlines.extend(subject_streamlines)
                
                # 应用FBC清洗（如果启用）
                if apply_fbc:
                    try:
                        cleaned_streamlines = clean_streamlines_with_fbc_gpu(
                            subject_streamlines,
                            verbose=False,
                            fbc_num_threads=fbc_num_threads,
                            compress_tol=compress_tol,
                            max_points=max_points,
                            kernel_params=kernel_params,
                            use_gpu=use_gpu
                        )
                        
                        # 如果清洗后有流线保留
                        if len(cleaned_streamlines) > 0:
                            # 创建并保存清洗后的流线
                            cleaned_sft = StatefulTractogram.from_sft(cleaned_streamlines, sft)
                            fbc_output_trk_path = os.path.join(fbc_cluster_dir, f"{subject_id}_fbc.trk")
                            save_trk(cleaned_sft, fbc_output_trk_path, bbox_valid_check=False)
                            cluster_clean_streamlines.extend(cleaned_streamlines)
                        else:
                            print(f"警告: 主体 {subject_id} 在聚类 {cluster_label} 中FBC清洗后没有剩余流线")
                    except Exception as e:
                        print(f"FBC清洗出现错误: {e}")

            # 为该聚类输出一次性合并的文件，便于核对和对比
            if cluster_raw_streamlines:
                merged_raw_sft = StatefulTractogram.from_sft(cluster_raw_streamlines, sft)
                merged_raw_path = os.path.join(cluster_dir, f"cluster_{cluster_label}_merged_raw.trk")
                save_trk(merged_raw_sft, merged_raw_path, bbox_valid_check=False)

            if apply_fbc and cluster_clean_streamlines:
                merged_clean_sft = StatefulTractogram.from_sft(cluster_clean_streamlines, sft)
                merged_clean_path = os.path.join(fbc_cluster_dir, f"cluster_{cluster_label}_merged_fbc.trk")
                save_trk(merged_clean_sft, merged_clean_path, bbox_valid_check=False)

        return f"成功处理 {labels_csv_path}"
    
    except Exception as e:
        return f"处理 {labels_csv_path} 时出错: {str(e)}"


def process_labels_by_subject(base_dir, trk_base_dir, subject_column='MATLAB_Label', 
                             cluster_column='Cluster_Label', apply_fbc=True, max_workers=None,
                             fbc_num_threads=None, compress_tol=1.0, max_points=32,
                             kernel_params=(0.8, 0.02, 0.5), use_gpu=False):
    """
    并行处理多个CSV文件，将每个小类别的纤维按人分组保存为trk文件
    
    参数:
        base_dir: 包含labels.csv文件的基础目录
        trk_base_dir: 包含原始trk文件的基础目录
        subject_column: labels.csv中表示人的列名
        cluster_column: labels.csv中表示小类别的列名
        apply_fbc: 是否应用FBC清洗
        max_workers: 最大工作进程数，默认为None（使用系统默认值）
    """
    # 首先收集所有的CSV文件路径
    csv_files = []
    for subdir, _, files in os.walk(base_dir):
        for file in files:
            if file == 'labels.csv':
                labels_csv_path = os.path.join(subdir, file)
                csv_files.append((subdir, labels_csv_path))
    
    start_time = time.time()
    print(f"找到 {len(csv_files)} 个CSV文件待处理")

    # process_single_csv(csv_files[0], trk_base_dir, subject_column, cluster_column, apply_fbc,
    #                             fbc_num_threads, compress_tol, max_points, kernel_params, use_gpu)

    # 使用进程池并行处理CSV文件
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_csv = {
            executor.submit(
                process_single_csv, csv_file, trk_base_dir, subject_column, cluster_column, apply_fbc,
                fbc_num_threads, compress_tol, max_points, kernel_params, use_gpu
            ): csv_file for csv_file in csv_files
        }

        # 检测是否在非交互式环境中运行
        is_interactive = hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()
        
        # 使用tqdm创建进度条
        with tqdm(total=len(csv_files), desc="处理进度", 
          disable=not is_interactive, 
          mininterval=600) as pbar:  # 非交互环境下每60秒更新一次
            for future in concurrent.futures.as_completed(future_to_csv):
                csv_file = future_to_csv[future]
                try:
                    result = future.result()
                    print(result)
                except Exception as e:
                    print(f"处理文件 {csv_file[1]} 时发生异常: {str(e)}")
                finally:
                    pbar.update(1)
    
    elapsed_time = time.time() - start_time
    print(f"所有数据处理完成，总耗时: {elapsed_time:.2f} 秒")


def calculate_subject_statistics(base_dir, subject_column='MATLAB_Label', cluster_column='Cluster_Label', include_fbc=True):
    """
    计算并输出每个主题在每个聚类中的流线统计信息，可选择包含FBC清洗后的统计
    """
    stats_data = []
    fbc_stats_data = []
    
    for subdir, _, files in os.walk(base_dir):
        for file in files:
            if file == 'labels.csv':
                labels_csv_path = os.path.join(subdir, file)
                category = os.path.basename(os.path.dirname(labels_csv_path))
                
                # 读取labels.csv
                labels_df = pd.read_csv(labels_csv_path)
                
                # 按小类别和人统计流线数量
                grouped_stats = labels_df.groupby([cluster_column, subject_column]).size().reset_index()
                grouped_stats.columns = [cluster_column, subject_column, 'streamline_count']
                grouped_stats['category'] = category
                stats_data.append(grouped_stats)
                
                # 如果包含FBC统计，遍历FBC清洗后的文件计算统计信息
                if include_fbc:
                    fbc_dir = os.path.join(subdir, 'fbc_cleaned_trks')
                    if os.path.exists(fbc_dir):
                        for cluster_dir in os.listdir(fbc_dir):
                            if not cluster_dir.startswith('cluster_'):
                                continue
                                
                            cluster_path = os.path.join(fbc_dir, cluster_dir)
                            cluster_label = int(cluster_dir.split('_')[1])
                            
                            # 直接遍历trk文件（移除人员文件夹逻辑）
                            for trk_file in os.listdir(cluster_path):
                                if trk_file.endswith('_fbc.trk'):
                                    # 文件名形如 "subject_id_fbc.trk"，提取 subject_id
                                    subject_id = trk_file.replace('_fbc.trk', '')
                                    trk_path = os.path.join(cluster_path, trk_file)
                                    
                                    # 读取TRK文件计算流线数量
                                    try:
                                        sft = load_trk(trk_path, reference="same", bbox_valid_check=False)
                                        fbc_stats_data.append({
                                            cluster_column: cluster_label,
                                            subject_column: subject_id,
                                            'streamline_count': len(sft.streamlines),
                                            'category': category,
                                            'type': 'fbc_cleaned'
                                        })
                                    except Exception as e:
                                        print(f"读取TRK文件出错 {trk_path}: {e}")
    
    if stats_data:
        # 合并原始统计数据
        all_stats = pd.concat(stats_data)
        all_stats['type'] = 'original'
        
        # 保存统计结果
        stats_path = os.path.join(base_dir, 'subject_cluster_statistics.csv')
        all_stats.to_csv(stats_path, index=False)
        
        # 如果有FBC统计数据，合并并保存
        if include_fbc and fbc_stats_data:
            fbc_stats = pd.DataFrame(fbc_stats_data)
            combined_stats = pd.concat([all_stats, fbc_stats])
            combined_stats_path = os.path.join(base_dir, 'subject_cluster_statistics_with_fbc.csv')
            combined_stats.to_csv(combined_stats_path, index=False)
            
            # 计算FBC清洗前后的流线保留率
            retention_data = []
            for (cat, cluster, subject), group in combined_stats.groupby(['category', cluster_column, subject_column]):
                if len(group) == 2:  # 确保有原始和FBC清洗后的记录
                    orig = group[group['type'] == 'original']['streamline_count'].values[0]
                    cleaned = group[group['type'] == 'fbc_cleaned']['streamline_count'].values[0]
                    retention_data.append({
                        'category': cat,
                        cluster_column: cluster,
                        subject_column: subject,
                        'original_count': orig,
                        'cleaned_count': cleaned,
                        'retention_rate': round(cleaned / orig * 100, 2) if orig > 0 else 0
                    })
            
            if retention_data:
                retention_df = pd.DataFrame(retention_data)
                retention_path = os.path.join(base_dir, 'fbc_retention_rates.csv')
                retention_df.to_csv(retention_path, index=False)
        
        return all_stats
    else:
        print("未找到统计数据")
        return None


if __name__ == "__main__":
    base_dir = '/data/mzx/Results2/clusters/'
    trk_base_dir = '/data/mzx/Results2/output_trks/'
    

    subject_column = 'MATLAB_Label'  # 或者labels.csv中实际表示人的列名
    cluster_column = 'Cluster_Label'  # 或者labels.csv中实际表示小类别的列名
    
    # 设置为True启用FBC清洗，False仅分组不清洗
    apply_fbc = True
    
    # 设置并行线程数，通常设置为CPU核心数的1-2倍
    # 可以根据具体硬件调整
    max_workers = 8  # 根据系统情况调整

    # 并行与线程数协调：若使用进程池，给每个进程一个较小的 OpenMP 线程数，避免过度竞争
    total_cores = os.cpu_count() or 8
    fbc_num_threads = max(1, total_cores // max(1, max_workers))

    # 压缩/内核参数（可按需调优）
    compress_tol = 1.0   # mm；None 表示不压缩
    max_points = 32      # 每条最多点数；None 表示不限制
    kernel_params = (0.8, 0.025, 0.7)
    
    # GPU 可用性（自动检测，可手动改 True/False）
    use_gpu = False
    try:
        use_gpu = is_gpu_available()
    except Exception:
        use_gpu = False

    print("GPU 可用性:", use_gpu)

    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)
    
    # 使用优化后的并行处理函数
    process_labels_by_subject(base_dir, trk_base_dir, subject_column, cluster_column, apply_fbc, max_workers,
                              fbc_num_threads=fbc_num_threads,
                              compress_tol=compress_tol,
                              max_points=max_points,
                              kernel_params=kernel_params,
                              use_gpu=use_gpu)
    
    # 计算并输出统计信息，包括FBC清洗前后的对比
    calculate_subject_statistics(base_dir, subject_column, cluster_column, include_fbc=apply_fbc)