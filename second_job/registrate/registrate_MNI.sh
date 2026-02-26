#!/bin/bash
set -e

T1=$(ls /data/mzx/data/MDD_dataset/DP037/registrate/T1_in_b0.nii.gz | head -n 1)
Atlas="/data/mzx/data/Yeo/Schaefer2018_100Parcels_7Networks_and_sgm.nii.gz"
output_prefix="/data/mzx/data/Yeo/Sub2Atlas"

echo "固定图像: $T1"

# 不存在则创建文件夹
if [ ! -d "${output_prefix}" ]; then
    mkdir -p "${output_prefix}"
fi

echo "批处理开始..."
echo "输出前缀: ${output_prefix}"
ANTS 3 -m PR[${T1},${Atlas},1,2] \
        -o ${output_prefix}/Sub2Atlas.nii \
        -i 30x99x11 \
        -t SyN[0.5] \
        -r Gauss[2,0] \
        --use-Histogram-Matching \
        --continue-affine true

WarpImageMultiTransform 3 \
    ${Atlas} \
    ${output_prefix}/atlas_label_in_dwi.nii.gz \
    -R ${T1} \
    ${output_prefix}/Sub2AtlasWarp.nii \
    ${output_prefix}/Sub2AtlasAffine.txt \
    --use-NN

mrconvert -force ${output_prefix}/atlas_label_in_dwi.nii.gz  ${output_prefix}/Yeo2011_7Networks.mif

# 并行执行第二段循环
for dir in /data/mzx/data/MDD_dataset/*/registrate/; do
    (
        # out_dir = '${dir}/registrate/'
        # 获取dir目录下的tck文件
        find ${dir} -maxdepth 1 -type f -name "*.tck" | while read tck; do
            filename=$(basename -- "$tck")
            
            
            prefix="${filename%.*}"
            if [ -f "${tck}" ] && [ -f "${output_prefix}/Yeo2011_7Networks.mif" ]; then
                output_csv="${dir}/${prefix}.csv"
                output_assign="${dir}/${prefix}_assignments.txt"
                tck2connectome "${tck}" "${output_prefix}/Yeo2011_7Networks.mif" "${output_csv}" -out_assignments "${output_assign}" -force
                echo "${tck} processed to ${output_csv} and ${output_assign}"
            else
                echo "Invalid file: ${tck} or ${output_prefix}/Yeo2011_7Networks.mif"
            fi
        done
    ) &
done
wait



echo "Batch processing completed."
