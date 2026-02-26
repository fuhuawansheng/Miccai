####################
# 将trk文件转换为mat文件 - 支持复杂目录结构
####################

import os
import numpy as np
import scipy.io as sio
from dipy.io.streamline import load_trk
import traceback
import multiprocessing as mp
from dipy.tracking.streamline import Streamlines
import argparse
import glob

def process_trk_file(args):
    trk_path, output_path = args
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 加载 .trk 文件时禁用边界框检查
        trk_data = load_trk(trk_path, "same", bbox_valid_check=False)
        streamlines = trk_data.streamlines
        
        # 移除无效的流线（如有必要）
        valid_streamlines = []
        for streamline in streamlines:
            if np.all(np.isfinite(streamline)):  # 检查是否所有值都是有限的
                valid_streamlines.append(streamline)
        
        if len(valid_streamlines) == 0:
            print(f"警告: {trk_path} 没有有效的流线，跳过处理")
            return
            
        # 准备一个空字典来存储当前文件的纤维流线
        fiber_struct = {}
        
        # 将每条有效流线添加到 fiber_struct 中
        for i, streamline in enumerate(valid_streamlines):
            field_name = f'Fiber_{i+1}'
            fiber_struct[field_name] = np.array(streamline)
        
        # 保存 .mat 文件
        sio.savemat(output_path, fiber_struct)
        print(f"流线已成功保存到 {output_path} ({len(valid_streamlines)}/{len(streamlines)} 流线有效)")
        
        return True
    except Exception as e:
        print(f"处理 {trk_path} 时出错: {str(e)}")
        traceback.print_exc()
        return False

def find_all_trk_files(base_dir, pattern):
    """查找符合模式的所有.trk文件"""
    search_pattern = os.path.join(base_dir, pattern)
    trk_files = glob.glob(search_pattern, recursive=True)
    return [f for f in trk_files if f.endswith('.trk')]

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='将TRK文件转换为MAT文件 - 支持复杂目录结构')
    parser.add_argument('-i', '--input', default='/data/mzx/Results/clusters/',
                        help='输入TRK文件的基础目录 (默认: /data/mzx/Results/clusters/)')
    parser.add_argument('-o', '--output', default='/data/mzx/Results/output_mats/',
                        help='输出MAT文件的目录 (默认: /data/mzx/Results/output_mats/)')
    parser.add_argument('-c', '--cores', type=int, default=0,
                        help='使用的CPU核心数 (默认: 所有可用核心)')
    parser.add_argument('-p', '--pattern', default='*/fbc_cleaned_trks/*/*/*.trk',
                        help='文件搜索模式 (默认: */fbc_cleaned_trks/*/*/*.trk)')
    parser.add_argument('-s', '--same-location', action='store_true',
                        help='将MAT文件保存在与TRK文件相同的位置，无论是否指定了输出目录')
    
    args = parser.parse_args()
    
    # 如果没有指定输出目录，使用输入目录
    if args.output is None:
        args.output = args.input
    
    # 查找所有符合模式的.trk文件
    trk_files = find_all_trk_files(args.input, args.pattern)
    
    if not trk_files:
        print(f"警告: 在 {args.input} 中使用模式 {args.pattern} 没有找到.trk文件")
        return
    
    print(f"找到 {len(trk_files)} 个TRK文件准备处理...")
    
    # 准备任务参数 - 保持目录结构
    task_args = []
    for trk_path in trk_files:
        # 计算相对路径，以保持输出目录结构与输入相同
        rel_path = os.path.relpath(trk_path, args.input)
        
        if args.same_location:
            # 将.mat文件保存在与.trk文件相同的位置
            mat_path = os.path.splitext(trk_path)[0] + '.mat'
        else:
            # 在指定的输出目录中保持相同的目录结构
            mat_path = os.path.join(args.output, os.path.splitext(rel_path)[0] + '.mat')
        
        task_args.append((trk_path, mat_path))
    
    # 创建进程池
    num_cores = mp.cpu_count() if args.cores <= 0 else min(args.cores, mp.cpu_count())
    print(f"使用 {num_cores} 个CPU核心进行并行处理")
    
    pool = mp.Pool(processes=num_cores)
    
    # 并行处理文件
    results = pool.map(process_trk_file, task_args)
    
    # 关闭进程池
    pool.close()
    pool.join()
    
    # 统计处理结果
    successful = sum(1 for r in results if r)
    total = len(trk_files)
    print(f"\n处理完成: {successful}/{total} 个文件成功转换为MAT格式")

if __name__ == "__main__":
    main()


# python write_trk_mat.py -i /data/mzx/Results/clusters/ -o /data/mzx/Results/output_mats/ -c 8 -p '*.trk'
# python write_trk_mat.py -i /data/mzx/Results/clusters/ -c 8 -p '*/fbc_cleaned_trks/*/*/*.trk' -s