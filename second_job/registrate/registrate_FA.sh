#!/bin/bash
set -Eeuo pipefail

# ===== 资源与并发控制 =====
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 数据根目录（可用环境变量覆盖），应与 registrate_T1.sh 中 ROOT 保持一致
: "${ROOT:=/data/mzx/data/MDD_dataset}"

CPU_TOTAL=$(nproc --all || echo 72)
MEM_GB=$(awk '/MemTotal/ {print int($2/1024/1024)}' /proc/meminfo 2>/dev/null || echo 500)
: "${MAX_JOBS_APPLY:=$(( CPU_TOTAL/2 ))}"
if (( MAX_JOBS_APPLY > 48 )); then MAX_JOBS_APPLY=48; fi

echo "并发设置: APPLY=${MAX_JOBS_APPLY}, CPU=${CPU_TOTAL}, MEM=${MEM_GB}GB"
echo "ROOT: ${ROOT}"

wait_for_slot() {
  local max="$1"
  while (( $(jobs -r -p | wc -l) >= max )); do
    wait -n || true
  done
}

# ===== 选定模板(固定图像) =====

ATLAS=$(ls /data/mzx/data/MDD_dataset/DP037/registrate/t1w_brain.nii.gz | head -n 1)
echo "固定图像: $ATLAS"

echo "阶段：将各被试 FA 映射到模板空间 (使用 b0_to_TEMPLATE.mat)"

success=0
fail=0
log_failed="failed_fa_subjects.txt"
: > "$log_failed"

for dir in "${ROOT}"/*/; do
  [[ -d "$dir" ]] || continue
  wait_for_slot "$MAX_JOBS_APPLY"
  (
    id=$(basename "$dir")
    reg_dir="${dir}registrate/"
    [[ -d "$reg_dir" ]] || { echo "SKIP ${id}: 缺少 registrate/ 目录"; exit 0; }

    # 需要的矩阵：b0_to_TEMPLATE.mat (由 registrate_T1.sh 产生)
    mat_b0_temp="${reg_dir}b0_to_TEMPLATE.mat"
    if [[ ! -f "$mat_b0_temp" ]]; then
      echo "SKIP ${id}: 缺少矩阵 $mat_b0_temp"
      exit 0
    fi

    # 查找 FA 图像（按优先级）
    fa_candidates=(
      "${dir}fa.nii.gz"
      "${dir}fa.nii"
      "${dir}dwi/fa.nii.gz"
      "${dir}dwi/fa.nii"
      "${dir}dt_FA.nii.gz"
      "${dir}dt_FA.nii"
      "${dir}dwi/dt_FA.nii.gz"
      "${dir}dwi/dt_FA.nii"
    )

    FA_SRC=""
    for f in "${fa_candidates[@]}"; do
      if [[ -f "$f" ]]; then
        FA_SRC="$f"
        break
      fi
    done

    if [[ -z "$FA_SRC" ]]; then
      echo "SKIP ${id}: 未找到 FA 图像"
      exit 0
    fi

    out_FA="${reg_dir}FA_to_template.nii.gz"

    echo "处理 ${id}: FA=$(basename "$FA_SRC")  矩阵=$(basename "$mat_b0_temp")"

    # 应用仿射（FA 通常使用三线性插值，若需保持数值更保守可加 -interp trilinear，默认即 trilinear）
    flirt -in "$FA_SRC" \
          -ref "$ATLAS" \
          -out "$out_FA" \
          -applyxfm -init "$mat_b0_temp"

    if [[ -f "$out_FA" ]]; then
      echo "完成 ${id}: 输出 $(basename "$out_FA")"
    else
      echo "失败 ${id}: 未生成 $out_FA"
      echo "$id" >> "${reg_dir}fa_failed.flag"
      exit 1
    fi
  ) && ((success++)) || { ((fail++)); echo "$(basename "$dir")" >> "$log_failed"; }
done
wait

echo "======================================"
echo "FA 配准完成"
echo "成功: $success  失败: $fail"
[[ $fail -gt 0 ]] && echo "失败列表: $log_failed"
echo "输出文件统一为：each_subject/registrate/FA_to_template.nii.gz"
echo "======================================"