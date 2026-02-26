
# cd /home/mzx/second_job/registrate
# bash registrate_T1.sh
# cd /home/mzx/second_job/
# python write_trk_to_tck.py --path /data/mzx/data/MDD_dataset/ --pattern "**/registrate/*.trk"
# cd /home/mzx/second_job/registrate
# sh registrate_MNI.sh
# cd /home/mzx/second_job/
# python write_txt_to_csv.py
# python cluster_atlas.py
# python write_trk_to_tck.py --path /data/mzx/Results2/output_trks/ --pattern "**/*.trk"
# python write_trk_mat.py -i /data/mzx/Results2/output_trks/ -o /data/mzx/Results2/output_mats/ -c 8 -p '*.trk'


# cd /home/mzx/second_job/scine
# matlab -nodisplay -nosplash -r "run('cosine.m'); exit;"

# cd /home/mzx/second_job/
# python cluster.py


# python cluster_fen.py
python subject_cluster_fen.py
# python generate_centroids_point.py

# 运行三种不同的基准线方法
# echo "开始运行 MATLAB LDDMM 三种基准线方法..."

# # 方法1: 垂直基准线 (默认)
# echo "========== 1. 运行垂直基准线方法 (perpendicular) =========="
# matlab -nodisplay -nosplash -r "process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate'); exit;"

# # 为垂直基准线生成图表
# echo "========== 1. 生成垂直基准线图表 =========="
# python plot_jacobian.py --base_dir /data/mzx/Results2/clusters/ --lddmm_path LDDMM_Registrate --search_mode hierarchical



# # 方法2: LDDMM迭代基准线
# echo "========== 2. 运行LDDMM迭代基准线方法 (lddmm) =========="
# matlab -nodisplay -nosplash -r "process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate_centroids'); exit;"

# # 为LDDMM迭代基准线生成图表
# echo "========== 2. 生成LDDMM迭代基准线图表 =========="
# python plot_jacobian.py --base_dir /data/mzx/Results2/clusters/ --lddmm_path LDDMM_Registrate_centroids --search_mode hierarchical

# # 方法3: 直线基准线
# echo "========== 3. 运行直线基准线方法 (straight) =========="
# matlab -nodisplay -nosplash -r "process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate_centroid_straight'); exit;"

# # 为直线基准线生成图表
# echo "========== 3. 生成直线基准线图表 =========="
# python plot_jacobian.py --base_dir /data/mzx/Results2/clusters/ --lddmm_path LDDMM_Registrate_centroid_straight --search_mode hierarchical


# echo "MATLAB LDDMM 三种基准线方法运行完成!"

# # 为三种基准线方法生成雅可比行列式图表
# echo "开始生成三种基准线方法的雅可比行列式图表..."




# echo "三种基准线方法的雅可比行列式图表生成完成!"
# python plot_momenta.py

# python convert_baselines_to_trk.py
# python write_trk_to_tck.py --path /data/mzx/Results2/clusters/2_16/centroids_avg_points/cluster_3 --pattern "*.trk"

# matlab -nodisplay -nosplash -r "run('LDDMM_generate_centriods2.m'); exit;"
# python write_trk_mat.py -i /data/mzx/Results/clusters/ -c 8 -p '*/fbc_cleaned_trks/*/*/*.trk' -s
# matlab -nodisplay -nosplash -r "run('LDDMM_generate_centriods.m'); exit;"
# python plot_centroids.py

echo “完成所有操作!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!“


# nohup sh piliang.sh >> piliang.log 2>&1 &
# 3742060
