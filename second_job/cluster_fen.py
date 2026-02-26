####################
# 根据cluster.py 得到的labels.csv文件，将每个类别的纤维流线保存为trk文件
import os
import pandas as pd
from dipy.io.streamline import load_trk, save_trk
from dipy.io.stateful_tractogram import StatefulTractogram, Space
import matplotlib.pyplot as plt

def process_labels_and_trk(base_dir, trk_base_dir):
    # 遍历clusters目录下的所有子目录
    for subdir, _, files in os.walk(base_dir):
        for file in files:
            if file == 'labels.csv':
                labels_csv_path = os.path.join(subdir, file)
                print(f"正在处理: {labels_csv_path}")

                # 读取labels.csv
                labels_df = pd.read_csv(labels_csv_path)

                # 定位到对应的trk文件
                trk_category = os.path.basename(os.path.dirname(labels_csv_path))
                trk_file_path = os.path.join(trk_base_dir, f"{trk_category}.trk")

                # 加载对应的大类trk文件
                if not os.path.exists(trk_file_path):
                    print(f"找不到对应的trk文件: {trk_file_path}")
                    continue

                # 修改此行，增加bbox_valid_check=False参数
                sft = load_trk(trk_file_path, reference="same", bbox_valid_check=False)
                all_streamlines = sft.streamlines

                # 按Cluster_Label分组保存
                output_dir = os.path.join(subdir, 'clustered_trks')
                os.makedirs(output_dir, exist_ok=True)

                cluster_groups = labels_df.groupby("Cluster_Label")

                for cluster_label, group in cluster_groups:
                    cluster_indices = group.index.tolist()  # 获取属于该Cluster_Label的索引

                    # 根据索引提取对应的流线
                    cluster_streamlines = [all_streamlines[idx] for idx in cluster_indices]

                    # 使用from_sft方法创建新的StatefulTractogram
                    cluster_sft = StatefulTractogram.from_sft(cluster_streamlines, sft)

                    # 保存为子trk文件，同样禁用边界检查
                    output_trk_path = os.path.join(output_dir, f"cluster_{cluster_label}.trk")
                    save_trk(cluster_sft, output_trk_path, bbox_valid_check=False)
                    print(f"保存子trk文件: {output_trk_path}")

    print("所有子目录处理完成。")

if __name__ == "__main__":
    base_dir = '/data/mzx/Results2//clusters/'
    trk_base_dir = '/data/mzx/Results2//output_trks/'
    process_labels_and_trk(base_dir, trk_base_dir)


# nohup python main_code/cluster_fen.py > main_code/cluster_fen.log 2>&1 &