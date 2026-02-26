%%%%%%%%%%%%%%%
% 获取轨迹的余弦系数
% 批量处理所有集群文件，将每个文件的结果保存到单独的.mat文件中

% 添加路径
addpath('/home/mzx');
addpath('/data/mzx');
addpath('/data/mzx/Results2');

% 启动并行计算池
if isempty(gcp('nocreate'))
    parpool('local', 16);
end

% 设置输入和输出.mat文件夹，每个文件包含相同数量的轨迹
input_dir = '/data/mzx/Results2//output_mats/';
input_csv = '/data/mzx/Results2//output_trks/';
output_dir = '/data/mzx/Results2//clusters/';
mat_files = dir(fullfile(input_dir, '*.mat'));

disp('Start processing files...');

% 使用parfor处理文件，但将save操作放在函数中
parfor file_idx = 1:length(mat_files)
    processAndSaveFile(file_idx, mat_files, input_dir, input_csv, output_dir);
end

% 关闭并行池
delete(gcp('nocreate'));

disp('All files processed successfully!');

% 处理单个文件的函数
function processAndSaveFile(file_idx, mat_files, input_dir, input_csv, output_dir)
    cluster = mat_files(file_idx).name(1:end-4);
    csv_file = fullfile(input_csv, [cluster, '_sources.csv']);
    
    fprintf('Processing file %d: %s\n', file_idx, mat_files(file_idx).name);
    
    mat_file_path = fullfile(input_dir, mat_files(file_idx).name);
    clusters = load(mat_file_path);
    cluster_names = fieldnames(clusters);

    % 预先分配空间
    num_tracks = length(cluster_names);
    betas_x = zeros(num_tracks, 10);  
    betas_y = zeros(num_tracks, 10);
    betas_z = zeros(num_tracks, 10);
    labels = cell(num_tracks, 1);
    files = cell(num_tracks, 1);
    
    % 读取csv文件数据
    csv_data = readtable(csv_file, 'ReadVariableNames', true);
    csv_labels = table2cell(csv_data(:, 1:3));
    
    for idx = 1:num_tracks
        tract = clusters.(cluster_names{idx})';
        [~, para] = parameterize_arclength(tract);
        [~, beta] = WFS_tracts_2(tract, para, 9, 0);
        
        % 赋值到局部变量
        betas_x(idx, :) = beta(1:10, 1)';
        betas_y(idx, :) = beta(1:10, 2)';
        betas_z(idx, :) = beta(1:10, 3)';
        
        label = [num2str(csv_labels{idx, 1}), '_', csv_labels{idx, 2}, '_', num2str(csv_labels{idx, 3})];
        labels{idx} = label;
        files{idx} = {mat_files(file_idx).name, num2str(idx)};
    end
    
    % 创建输出目录并保存
    subfolder_path = fullfile(output_dir, cluster);
    if ~exist(subfolder_path, 'dir')
        mkdir(subfolder_path);
    end
    
    save_file = fullfile(subfolder_path, 'cosine_coeffs.mat');
    
    % 重命名变量以符合原始需求
    current_betas_x = betas_x;
    current_betas_y = betas_y;
    current_betas_z = betas_z;
    current_labels = labels;
    current_files = files;
    
    save(save_file, 'current_betas_x', 'current_betas_y', 'current_betas_z', 'current_labels', 'current_files', '-v7.3');
    
    fprintf('Completed processing file %d: %s\n', file_idx, cluster);
end

%% 运行命令: nohup matlab -nosplash -nodesktop < cosine.m 1>running.log 2>running.err &