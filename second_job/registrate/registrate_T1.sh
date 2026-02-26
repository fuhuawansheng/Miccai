#!/bin/bash
set -Eeuo pipefail

# 限制数值库线程，降低单进程占用
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

ROOT="/data/mzx/data/MDD_dataset"

# 并发上限（可被环境变量覆盖）
CPU_TOTAL=$(nproc --all || echo 72)
MEM_GB=$(awk '/MemTotal/ {print int($2/1024/1024)}' /proc/meminfo 2>/dev/null || echo 500)
: "${MAX_JOBS_FLIRT:=$(( CPU_TOTAL/2 ))}"     # 默认 36（72核）
: "${MAX_JOBS_MATLAB:=$(( CPU_TOTAL/6 ))}"    # 默认 12（72核）
# 保护上限，避免 I/O 抖动
if (( MAX_JOBS_FLIRT > 40 )); then MAX_JOBS_FLIRT=40; fi
if (( MAX_JOBS_MATLAB > 16 )); then MAX_JOBS_MATLAB=16; fi
echo "并发设置: FLIRT=${MAX_JOBS_FLIRT}, MATLAB=${MAX_JOBS_MATLAB}, CPU=${CPU_TOTAL}, MEM=${MEM_GB}GB"

wait_for_slot() {
  local max="$1"
  while (( $(jobs -r -p | wc -l) >= max )); do
    wait -n || true
  done
}


echo "阶段1：T1 配准到 b0 ..."
for dir in "${ROOT}"/*/; do
  wait_for_slot "$MAX_JOBS_FLIRT"
  (
    out="${dir}registrate/"
    mkdir -p "${out}"
    t1="${dir}t1w_brain.nii.gz"
    b0="${dir}meanb0_brain.nii.gz"

    flirt -in "${t1}" -ref "${b0}" \
      -out "${out}t1w_brain.nii.gz" \
      -omat "${out}T1_to_b0.mat" \
      -cost corratio -dof 12

    convert_xfm -omat "${out}b0_to_T1.mat" -inverse "${out}T1_to_b0.mat"
    echo "完成：$(basename "$dir") T1->b0"
  ) &
done
wait
echo "T1 配准到 b0 完成"

ATLAS=$(ls /data/mzx/data/MDD_dataset/DP037/registrate/t1w_brain.nii.gz | head -n 1)
echo "固定图像: $ATLAS"


echo "阶段2：T1 配准到模板，并变换轨迹 ..."
for dir in "${ROOT}"/*/; do
  wait_for_slot "$MAX_JOBS_MATLAB"
  (
    id=$(basename "$dir")
    out="${dir}registrate/"
    t1="${dir}t1w_brain.nii.gz"
    trk_in="${dir}track.trk"



    flirt -in "${t1}" -ref "${ATLAS}" \
      -out "${out}T1_to_mni.nii.gz" \
      -omat "${out}T1_to_TEMPLATE.mat" \
      -dof 12 -cost corratio

    [[ -f "${out}T1_to_mni.nii" ]] || gunzip -f "${out}T1_to_mni.nii.gz"

    convert_xfm -omat "${out}b0_to_TEMPLATE.mat" \
      -concat "${out}T1_to_TEMPLATE.mat" "${out}b0_to_T1.mat"

    if [[ -f "$trk_in" ]]; then
      # 将 MATLAB 输出写入日志，避免终端刷屏
      matlab -nojvm -nodisplay -nosplash -singleCompThread -r "try; \
        addpath('/home/mzx/main_code/registrate/'); \
        affine_trk('${out}b0_to_TEMPLATE.mat', \
                   '${out}T1_to_mni.nii', \
                   '${trk_in}', \
                   '${out}${id}.trk'); \
        catch e; disp(getReport(e)); exit(1); end; exit(0);" \
        > "${out}matlab_${id}.log" 2>&1
      echo "完成: ${id} 轨迹 -> 模板"
    else
      echo "SKIP ${id}: 未找到轨迹 ${trk_in}"
    fi
  ) &
done
wait

echo "配准完成"