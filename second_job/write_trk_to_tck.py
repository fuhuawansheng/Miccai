import os
import nibabel as nib
import glob
import argparse


def convert_trk_to_tck(base_dir, pattern="**/*.trk", recursive=True):
    """
    将指定目录下的所有TRK文件转换为TCK格式
    
    参数:
        base_dir: 基础目录路径
        pattern: 文件搜索模式
        recursive: 是否递归搜索子目录
    """
    # 获取所有符合条件的TRK文件
    search_path = os.path.join(base_dir, pattern)
    trk_files = glob.glob(search_path, recursive=recursive)
    
    print(f'在"{base_dir}"中找到 {len(trk_files)} 个轨迹文件。')
    
    # 转换每个文件
    success_count = 0
    error_count = 0
    for filename in trk_files:
        f_name_trk = filename
        f_name_tck = filename.replace(".trk", ".tck")
        
        # 检查是否已经存在TCK文件，如果存在则删除
        if os.path.exists(f_name_tck):
            os.remove(f_name_tck)

            
        try:
            trk_file = nib.streamlines.load(f_name_trk)
            # 创建 TckFile 并保存
            nib.streamlines.TckFile(trk_file.tractogram).save(f_name_tck)
            success_count += 1
            print(f"成功转换: {f_name_trk} → {f_name_tck}")
        except Exception as e:
            error_count += 1
            print(f"转换错误 ({filename}): {e}")
    
    print(f"\n转换完成: 成功 {success_count} 个, 失败 {error_count} 个")


if __name__ == "__main__":
    # 设置命令行参数解析器
    parser = argparse.ArgumentParser(description='将TRK格式文件转换为TCK格式')
    parser.add_argument('--path', '-p', type=str, required=True,
                       help='要处理的目录路径')
    parser.add_argument('--pattern', type=str, default='**/*.trk',
                       help='文件匹配模式，默认为"**/*.trk"')
    parser.add_argument('--no-recursive', action='store_false', dest='recursive',
                       help='不递归搜索子目录')
    
    # 解析命令行参数
    args = parser.parse_args()
    
    # 执行转换
    convert_trk_to_tck(args.path, args.pattern, args.recursive)


# python write_trk_to_tck.py --path /data/mzx/Results/output_trks/
# python write_trk_to_tck.py --path /data/mzx/data/ --pattern "**/registrate/*.trk"
# python write_trk_to_tck.py --path /data/mzx/Results/output_trks/ --no-recursive
# python write_trk_to_tck.py -p /data/mzx/data/
# python write_trk_to_tck.py --path /data/mzx/Results2/clusters/6_7/centroids_avg_points/cluster_9 --pattern "*.trk"