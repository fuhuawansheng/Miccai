#############
# 使用atlas进行配准
#############


import os
import csv
import numpy as np
from collections import defaultdict
import glob

# 导入dipy相关模块
from dipy.io.streamline import load_trk, save_trk
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from threading import Lock
import concurrent.futures

# 输入目录
csv_dir = '/data/mzx/Results2/csv_files'
trk_dir = '/data/mzx/data/MDD_dataset/'  # 存放 TRK 文件的目录


output_trk_dir = '/data/mzx/Results2/output_trks'  # 输出聚类后的 TRK 文件目录

if not os.path.exists(output_trk_dir):
    os.makedirs(output_trk_dir)

# 用于保存每个类别的纤维数据
categories = defaultdict(list)
existing_person_ids = set()



# 用于线程安全的数据结构
categories_lock = Lock()
person_ids_lock = Lock()

def process_csv_file(filename):
    """处理单个CSV文件的函数"""
    if not filename.endswith('.csv'):
        return {}, set()
    
    input_csv_path = os.path.join(csv_dir, filename)
    person_id = filename.replace('.csv', '')
    
    local_categories = defaultdict(list)
    local_person_ids = set()
    
    with open(input_csv_path, 'r') as csv_file:
        csv_reader = csv.reader(csv_file)
        header = next(csv_reader)  # 跳过表头
        
        for row in csv_reader:
            # 第二列和第三列作为类别
            start_node = row[1]
            end_node = row[2]
            
            # 记录是否需要翻转纤维
            needs_flip = False
            if int(start_node) > int(end_node):
                start_node, end_node = end_node, start_node
                needs_flip = True  # 标记需要翻转纤维方向
            
            # 类别标识符
            category = f'{start_node}_{end_node}'
            
            # 获取流线索引
            streamline_index = int(row[0])
            
            # 将当前人的编号、纤维信息和翻转标志添加到对应类别
            local_categories[category].append((person_id, streamline_index, needs_flip))
            local_person_ids.add(person_id)
    
    return local_categories, local_person_ids

def load_trk_file(person_id):
    """加载单个TRK文件的函数"""
    trk_file_name = f'{person_id}.trk'
    person_name = person_id
    trk_file_path = os.path.join(trk_dir, person_name, 'registrate', trk_file_name)
    
    if os.path.exists(trk_file_path):
        try:
            trk_data = load_trk(trk_file_path, reference="/data/mzx/data/MDD_dataset/DP037/registrate/t1w_brain.nii.gz")
            return person_id, trk_data
        except Exception as e:
            print(f"Error loading TRK file for person {person_id}: {e}")
            print(f"Program terminating because required data file is missing.")
            exit(1)
    else:
        print(f"Error: TRK file for person {person_id} not found at path: {trk_file_path}")
        print(f"Program terminating because required data file is missing.")
        exit(1)

# 并行遍历CSV文件
print("开始并行处理CSV文件...")
csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    # 提交所有CSV文件处理任务
    future_to_file = {executor.submit(process_csv_file, filename): filename 
                      for filename in csv_files}
    
    # 收集结果
    for future in concurrent.futures.as_completed(future_to_file):
        filename = future_to_file[future]
        try:
            local_categories, local_person_ids = future.result()
            
            # 线程安全地合并结果
            with categories_lock:
                for category, fibers in local_categories.items():
                    categories[category].extend(fibers)
            
            with person_ids_lock:
                existing_person_ids.update(local_person_ids)
            
            print(f"已处理CSV文件: {filename}")
        except Exception as e:
            print(f"处理CSV文件 {filename} 时出错: {e}")

print(f"CSV文件处理完成，共发现 {len(existing_person_ids)} 个人的数据")

# 并行加载所有需要的TRK文件
print("开始并行加载TRK文件...")
person_trk_data = {}

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    # 提交所有TRK文件加载任务
    future_to_person = {executor.submit(load_trk_file, person_id): person_id 
                        for person_id in existing_person_ids}
    
    # 收集结果
    for future in concurrent.futures.as_completed(future_to_person):
        person_id = future_to_person[future]
        try:
            loaded_person_id, trk_data = future.result()
            person_trk_data[loaded_person_id] = trk_data
            print(f"已加载TRK文件: {person_id}")
        except Exception as e:
            print(f"加载TRK文件 {person_id} 时出错: {e}")

print(f"TRK文件加载完成，共加载 {len(person_trk_data)} 个文件")

# 在处理纤维之前添加诊断代码
def check_streamline_bounds_dipy(streamline, reference_sft):
    """使用DIPY内置方法检查边界"""
    if len(streamline) == 0:
        return False, "Empty streamline"
    
    try:
        # 使用from_sft方法创建临时的StatefulTractogram
        temp_sft = StatefulTractogram.from_sft([streamline], reference_sft)
        
        # 使用DIPY的内置检查
        is_valid = temp_sft.is_bbox_in_vox_valid()
        
        if not is_valid:
            return False, "DIPY boundary check failed"
        
        return True, "OK"
    except Exception as e:
        return False, f"Error in boundary check: {e}"

def batch_check_streamlines_bounds(streamlines_list, reference_sft):
    """批量检查流线边界，避免重复创建StatefulTractogram"""
    if not streamlines_list:
        return []
    
    try:
        # 一次性创建包含所有流线的StatefulTractogram
        temp_sft = StatefulTractogram.from_sft(streamlines_list, reference_sft)
        
        # 一次性检查所有流线的边界
        overall_valid = temp_sft.is_bbox_in_vox_valid()
        
        if overall_valid:
            # 如果整体有效，返回所有流线都有效
            return [True] * len(streamlines_list)
        else:
            # 如果整体无效，逐个检查（但数量应该很少）
            individual_results = []
            for streamline in streamlines_list:
                try:
                    single_sft = StatefulTractogram.from_sft([streamline], reference_sft)
                    is_valid = single_sft.is_bbox_in_vox_valid()
                    individual_results.append(is_valid)
                except:
                    individual_results.append(False)
            return individual_results
            
    except Exception as e:
        print(f"批量边界检查失败: {e}")
        return [False] * len(streamlines_list)

# 您的主循环
for category, fibers in categories.items():
    print(category, ' ', len(fibers))
    reference_sft = None

    # 收集该类别的所有流线
    collected_fibers = []
    fiber_info_list = []

    for person_id, streamline_index, needs_flip in fibers:
        if person_id in person_trk_data:
            trk_data = person_trk_data[person_id]

            if reference_sft is None:
                reference_sft = trk_data

            if 0 <= streamline_index < len(trk_data.streamlines):
                fiber = trk_data.streamlines[streamline_index]
                # 需要翻转则反转点序
                if needs_flip:
                    fiber = fiber[::-1].copy()
                collected_fibers.append(fiber)
                fiber_info_list.append((person_id, streamline_index, needs_flip))

    if collected_fibers and reference_sft is not None:
        fibers_data = collected_fibers
        kept_infos = fiber_info_list
    else:
        fibers_data = []
        kept_infos = []

    # 保存 TRK 与来源信息
    if fibers_data and reference_sft is not None:
        new_sft = StatefulTractogram.from_sft(fibers_data, reference_sft)
        new_trk_filename = f'{category}.trk'
        new_trk_path = os.path.join(output_trk_dir, new_trk_filename)

        try:
            save_trk(new_sft, new_trk_path)
            print(f'保存类别 {category} 到 {new_trk_path}')
        except Exception as e:
            print(f"Error saving TRK file for category {category}: {e}")
            continue

        # 写来源信息 CSV
        source_info_csv = os.path.join(output_trk_dir, f'{category}_sources.csv')
        with open(source_info_csv, 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(['Fiber_Index', 'Source_Subject', 'Original_Index', 'Was_Flipped'])
            for i, (pid, orig_idx, was_flipped) in enumerate(kept_infos):
                csv_writer.writerow([i, pid, orig_idx, int(was_flipped)])
    else:
        print(f'类别 {category} 无有效流线，跳过保存')
