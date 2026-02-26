import os
import argparse
import glob
import nibabel as nib
from nibabel.streamlines import Field
from nibabel.orientations import aff2axcodes

def find_reference_image(tck_dir, common_patterns=None):
    """
    在TCK文件所在目录中寻找合适的参考图像
    """
    if common_patterns is None:
        common_patterns = [
            "*brain*.nii.gz",
            "*mask*.nii.gz", 
            "*dwi*.nii.gz",
            "*b0*.nii.gz",
            "*fa*.nii.gz",
            "*.nii.gz"
        ]
    
    for pattern in common_patterns:
        search_path = os.path.join(tck_dir, pattern)
        matches = glob.glob(search_path)
        if matches:
            # 返回第一个匹配的文件
            ref_file = matches[0]
            print(f"  📍 找到参考图像: {os.path.basename(ref_file)}")
            return ref_file
    
    return None

def convert_tck_to_trk(tck_file, anatomy_file, trk_file):
    """
    Convert a .tck file to .trk format based on the given anatomy file.
    """
    try:
        nii = nib.load(anatomy_file)

        # Create header for trk file
        header = {}
        header[Field.VOXEL_TO_RASMM] = nii.affine.copy()
        header[Field.VOXEL_SIZES] = nii.header.get_zooms()[:3]
        header[Field.DIMENSIONS] = nii.shape[:3]
        header[Field.VOXEL_ORDER] = "".join(aff2axcodes(nii.affine))

        # Load tck file and save as trk
        tck = nib.streamlines.load(tck_file)
        nib.streamlines.save(tck.tractogram, trk_file, header=header)
        
        print(f"  ✅ 成功转换: {os.path.basename(tck_file)} -> {os.path.basename(trk_file)}")
        print(f"     保存位置: {os.path.dirname(trk_file)}")
        return True
        
    except Exception as e:
        print(f"  ❌ 转换失败 {os.path.basename(tck_file)}: {str(e)}")
        return False

def batch_convert_with_pattern(input_dir, anatomy_file, output_dir, pattern="**/*.tck", 
                              recursive=True, auto_reference=False, ref_patterns=None,
                              same_dir_output=False):
    """
    Convert all .tck files matching pattern to .trk format.
    """
    # 如果不是同目录输出，则需要创建输出目录
    if not same_dir_output and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📁 创建输出目录: {output_dir}")

    # 使用glob查找所有匹配的tck文件
    search_path = os.path.join(input_dir, pattern)
    tck_files = glob.glob(search_path, recursive=recursive)
    
    if not tck_files:
        print(f"❌ 在 {input_dir} 中没有找到匹配 '{pattern}' 的TCK文件")
        return

    print(f"🔍 在 '{input_dir}' 中找到 {len(tck_files)} 个TCK文件")
    if same_dir_output:
        print("💾 输出策略: TRK文件保存在TCK文件同目录下")
    else:
        print(f"💾 输出策略: TRK文件保存到 {output_dir}")
    print("-" * 60)
    
    success_count = 0
    error_count = 0
    skipped_count = 0

    # 转换每个文件
    for i, tck_file_path in enumerate(tck_files, 1):
        print(f"[{i}/{len(tck_files)}] 处理: {tck_file_path}")
        
        # 确定使用的参考图像
        current_anatomy_file = anatomy_file
        
        if auto_reference:
            # 自动寻找同目录下的参考图像
            tck_dir = os.path.dirname(tck_file_path)
            auto_ref = find_reference_image(tck_dir, ref_patterns)
            
            if auto_ref:
                current_anatomy_file = auto_ref
            elif anatomy_file is None:
                print(f"  ⚠️  跳过: 未找到参考图像且未提供全局参考文件")
                skipped_count += 1
                continue
            else:
                print(f"  📍 使用全局参考图像: {os.path.basename(anatomy_file)}")
        
        # 确定输出路径
        if same_dir_output:
            # 在TCK文件同目录下生成TRK文件
            trk_file_path = tck_file_path.replace('.tck', '.trk')
        else:
            # 在指定的输出目录下生成TRK文件，保持相对路径结构
            rel_path = os.path.relpath(tck_file_path, input_dir)
            trk_file_name = rel_path.replace('.tck', '.trk')
            trk_file_path = os.path.join(output_dir, trk_file_name)
            
            # 确保输出目录存在
            trk_dir = os.path.dirname(trk_file_path)
            if not os.path.exists(trk_dir):
                os.makedirs(trk_dir)
        
        # 执行转换
        if convert_tck_to_trk(tck_file_path, current_anatomy_file, trk_file_path):
            success_count += 1
        else:
            error_count += 1
        
        print()  # 空行分隔

    print("=" * 60)
    print(f"转换完成: ✅ 成功 {success_count} 个, ❌ 失败 {error_count} 个, ⚠️ 跳过 {skipped_count} 个")

def batch_convert_simple(input_dir, anatomy_file, output_dir, auto_reference=False, 
                        ref_patterns=None, same_dir_output=False):
    """
    Convert all .tck files in the input directory to .trk format.
    """
    # 如果不是同目录输出，则需要创建输出目录
    if not same_dir_output and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📁 创建输出目录: {output_dir}")

    # Get all .tck files in the input directory
    tck_files = [f for f in os.listdir(input_dir) if f.endswith('.tck')]
    
    if not tck_files:
        print(f"❌ 在 {input_dir} 中没有找到TCK文件")
        return

    print(f"🔍 在 '{input_dir}' 中找到 {len(tck_files)} 个TCK文件")
    if same_dir_output:
        print("💾 输出策略: TRK文件保存在TCK文件同目录下")
    else:
        print(f"💾 输出策略: TRK文件保存到 {output_dir}")
    print("-" * 60)
    
    success_count = 0
    error_count = 0
    skipped_count = 0

    # Iterate over each .tck file and convert it
    for i, tck_file in enumerate(tck_files, 1):
        tck_file_path = os.path.join(input_dir, tck_file)
        print(f"[{i}/{len(tck_files)}] 处理: {tck_file}")
        
        # 确定使用的参考图像
        current_anatomy_file = anatomy_file
        
        if auto_reference:
            # 自动寻找同目录下的参考图像
            auto_ref = find_reference_image(input_dir, ref_patterns)
            
            if auto_ref:
                current_anatomy_file = auto_ref
            elif anatomy_file is None:
                print(f"  ⚠️  跳过: 未找到参考图像且未提供全局参考文件")
                skipped_count += 1
                continue
            else:
                print(f"  📍 使用全局参考图像: {os.path.basename(anatomy_file)}")
        
        # 确定输出路径
        if same_dir_output:
            # 在TCK文件同目录下生成TRK文件
            trk_file_path = tck_file_path.replace('.tck', '.trk')
        else:
            # 在指定的输出目录下生成TRK文件
            trk_file_name = tck_file.replace('.tck', '.trk')
            trk_file_path = os.path.join(output_dir, trk_file_name)
        
        # 执行转换
        if convert_tck_to_trk(tck_file_path, current_anatomy_file, trk_file_path):
            success_count += 1
        else:
            error_count += 1
        
        print()  # 空行分隔

    print("=" * 60)
    print(f"转换完成: ✅ 成功 {success_count} 个, ❌ 失败 {error_count} 个, ⚠️ 跳过 {skipped_count} 个")

def main():
    parser = argparse.ArgumentParser(description='将TCK格式文件转换为TRK格式')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                       help='输入目录路径（包含TCK文件）')
    parser.add_argument('--anatomy_file', '-a', type=str, default=None,
                       help='解剖参考文件路径（.nii.gz）。如果使用--auto-reference，此参数可选')
    parser.add_argument('--output_dir', '-o', type=str, default=None,
                       help='输出目录路径。如果使用--same-dir，此参数可选')
    parser.add_argument('--pattern', '-p', type=str, default='**/*.tck',
                       help='文件匹配模式，默认为"**/*.tck"（递归搜索所有TCK文件）')
    parser.add_argument('--no-recursive', action='store_false', dest='recursive',
                       help='不递归搜索子目录')
    parser.add_argument('--simple', action='store_true',
                       help='简单模式：只转换指定目录下的TCK文件，不递归')
    parser.add_argument('--auto-reference', action='store_true',
                       help='自动在每个TCK文件所在目录中寻找参考图像')
    parser.add_argument('--same-dir', action='store_true',
                       help='将TRK文件保存在TCK文件的同一目录下（推荐）')
    parser.add_argument('--ref-patterns', nargs='+', 
                       default=['*brain*.nii.gz', '*mask*.nii.gz', '*dwi*.nii.gz', '*b0*.nii.gz', '*fa*.nii.gz'],
                       help='参考图像搜索模式列表，按优先级排序')

    args = parser.parse_args()

    # 检查输入目录是否存在
    if not os.path.exists(args.input_dir):
        print(f"❌ 错误: 输入目录不存在: {args.input_dir}")
        return

    # 检查输出策略
    if not args.same_dir and not args.output_dir:
        print("❌ 错误: 必须指定 --output_dir 或使用 --same-dir")
        return

    # 检查解剖文件（如果提供了的话）
    if args.anatomy_file and not os.path.exists(args.anatomy_file):
        print(f"❌ 错误: 解剖参考文件不存在: {args.anatomy_file}")
        return

    # 如果没有提供全局参考文件且没有开启自动搜索，则报错
    if not args.anatomy_file and not args.auto_reference:
        print("❌ 错误: 必须提供 --anatomy_file 或开启 --auto-reference")
        return

    print("🚀 TCK to TRK 转换工具")
    print("=" * 60)
    print(f"📂 输入目录: {args.input_dir}")
    if args.anatomy_file:
        print(f"📍 解剖参考文件: {args.anatomy_file}")
    if args.same_dir:
        print(f"💾 输出策略: 同目录输出（推荐）")
    else:
        print(f"📁 输出目录: {args.output_dir}")
    print(f"🔍 搜索模式: {args.pattern}")
    print(f"📁 递归搜索: {args.recursive}")
    print(f"🔄 自动参考: {args.auto_reference}")
    if args.auto_reference:
        print(f"🎯 参考模式: {args.ref_patterns}")
    print("=" * 60)

    # 执行转换
    if args.simple:
        batch_convert_simple(args.input_dir, args.anatomy_file, args.output_dir, 
                           args.auto_reference, args.ref_patterns, args.same_dir)
    else:
        batch_convert_with_pattern(args.input_dir, args.anatomy_file, args.output_dir, 
                                 args.pattern, args.recursive, 
                                 args.auto_reference, args.ref_patterns, args.same_dir)

if __name__ == '__main__':
    main()

# 使用示例：

# 1. 同目录输出 + 自动参考（最常用，推荐）
# python write_tck_to_trk.py \
#   --input_dir /data/mzx/test \
#   --pattern "**/dwi/track.tck" \
#   --auto-reference \
#   --same-dir

# 2. 同目录输出 + 全局参考文件
# python write_tck_to_trk.py \
#   --input_dir /data/mzx/test \
#   --anatomy_file /data/mzx/data/data/3004/brain_in_dwi.nii.gz \
#   --pattern "**/dwi/track.tck" \
#   --same-dir

# 3. 指定输出目录（特殊情况）
# python write_tck_to_trk.py \
#   --input_dir /data/mzx/test \
#   --output_dir /data/mzx/Results/converted_trks \
#   --pattern "**/dwi/track.tck" \
#   --auto-reference

# 4. 混合策略：自动参考 + 全局备用 + 同目录输出
# python write_tck_to_trk.py \
#   --input_dir /data/mzx/test \
#   --anatomy_file /data/mzx/data/data/3004/brain_in_dwi.nii.gz \
#   --pattern "**/dwi/track.tck" \
#   --auto-reference \
#   --same-dir

# 5. 简单模式 + 同目录
# python write_tck_to_trk.py \
#   --input_dir /data/mzx/test/subject001/dwi \
#   --simple \
#   --auto-reference \
#   --same-dir

# python write_tck_to_trk.py   --input_dir /data/mzx/test --pattern "**/dwi/track.tck" --auto-reference --same-dir --ref-patterns "dwi_align_center_denoise_unring_preproc_pad_unbiased_epi_meanb0_brain.nii.gz"