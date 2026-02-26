import os
import csv
import glob

input_dir = '/data/mzx/data/MDD_dataset/*/registrate'
output_dir = '/data/mzx//Results2/csv_files'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

input_dir = glob.glob(input_dir)


for dir in input_dir:
    for filename in os.listdir(dir):
        if filename.endswith('_assignments.txt'):
            input_path = os.path.join(dir, filename)
            output_path = os.path.join(output_dir, filename.replace('_assignments.txt', '.csv'))
            
            with open(input_path, 'r') as txt_file, open(output_path, 'w', newline='') as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(['Streamline', 'Start_Node', 'End_Node'])  # 写入CSV文件的表头
                
                # 跳过第一行
                next(txt_file)
                
                for i, line in enumerate(txt_file):
                    streamline_info = line.strip().split()
                    csv_writer.writerow([i] + streamline_info)
            
            print(f'Converted {input_path} to {output_path}')