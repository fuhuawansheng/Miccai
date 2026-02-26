%%%%%%%%%%%%%%%
% 获取流线的余弦级数
% 处理指定目录下的mat文件，将其转为余弦级数后存放在同级目录下

% 添加路径
addpath('/home/mzx');
addpath('/data/mzx');
addpath('/data/mzx/Results');

% 初始化并行计算池
if isempty(gcp('nocreate'))
    parpool('local', 24);
end

% 指定新的处理目录
base_dir = '/data/mzx/Results/clusters/';
% 获取所有符合条件的mat文件（搜索模式：/data/mzx/Results/clusters/*/fbc_cleaned_trks/*/*/*.mat）
all_mat_files = dir(fullfile(base_dir, '*/fbc_cleaned_trks/*/*/*.mat'));

% 筛选出仅包含原始数据的mat文件，排除已经处理过的_cosine.mat文件
valid_files_idx = [];
for i = 1:length(all_mat_files)
    if ~contains(all_mat_files(i).name, '_cosine.mat')
        valid_files_idx = [valid_files_idx, i];
    end
end
mat_files_info = all_mat_files(valid_files_idx);

% 创建用于并行计算存储的单元数组
betas_x_cell = cell(length(mat_files_info), 1);
betas_y_cell = cell(length(mat_files_info), 1);
betas_z_cell = cell(length(mat_files_info), 1);
files_cell = cell(length(mat_files_info), 1);

disp(['Found ', num2str(length(mat_files_info)), ' mat files to process']);
% 打印mat文件路径
for i = 1:min(10, length(mat_files_info))
    disp(fullfile(mat_files_info(i).folder, mat_files_info(i).name));
end
disp('Start processing files...');

% 并行处理各个文件，计算得到结果后暂存到 cell 中
parfor file_idx = 1:length(mat_files_info)
    mat_file_path = fullfile(mat_files_info(file_idx).folder, mat_files_info(file_idx).name);
    
    % 检查输出文件是否已存在，如果存在则跳过
    [folder_path, file_name, ~] = fileparts(mat_file_path);
    save_file = fullfile(folder_path, [file_name, '_cosine.mat']);
    
    if exist(save_file, 'file')
        disp(['File already processed, skipping: ', mat_file_path]);
        continue;
    end
    
    disp(['Processing: ', mat_file_path]);
    
    try
        % 加载mat文件
        clusters = load(mat_file_path);
        cluster_names = fieldnames(clusters);

        % 预先分配足够的空间
        num_tracks = length(cluster_names);
        current_betas_x = zeros(num_tracks, 10);  
        current_betas_y = zeros(num_tracks, 10);
        current_betas_z = zeros(num_tracks, 10);
        current_files = cell(num_tracks, 1);
        
        for idx = 1:num_tracks
            tract = clusters.(cluster_names{idx})';
            [~, para] = parameterize_arclength(tract);
            [~, beta] = WFS_tracts_2(tract, para, 9, 0);
            
            % 直接赋值
            current_betas_x(idx, :) = beta(1:10, 1)';
            current_betas_y(idx, :) = beta(1:10, 2)';
            current_betas_z(idx, :) = beta(1:10, 3)';
            
            % 只记录索引，不生成标签
            current_files{idx} = idx;
        end
        
        % 将本次文件结果先放到 cell
        betas_x_cell{file_idx} = current_betas_x;
        betas_y_cell{file_idx} = current_betas_y;
        betas_z_cell{file_idx} = current_betas_z;
        files_cell{file_idx} = current_files;
        
        disp('##########################################');
        fprintf('Completed processing file %d: %s\n', file_idx, mat_file_path);
    catch e
        disp(['Error processing file: ', mat_file_path]);
        disp(['Error message: ', e.message]);
        disp(['Error stack: ']);
        disp(getReport(e, 'extended'));
    end
end

% 关闭并行池
delete(gcp('nocreate'));

% 保存文件在并行池外面
for file_idx = 1:length(mat_files_info)
    % 只处理成功计算的文件
    if ~isempty(betas_x_cell{file_idx})
        mat_file_path = fullfile(mat_files_info(file_idx).folder, mat_files_info(file_idx).name);
        [folder_path, file_name, ~] = fileparts(mat_file_path);
        
        % 将结果保存与源文件同名的mat文件
        save_file = fullfile(folder_path, [file_name, '_cosine.mat']);
        betas_x = betas_x_cell{file_idx};
        betas_y = betas_y_cell{file_idx};
        betas_z = betas_z_cell{file_idx};
        fiber_indices = files_cell{file_idx};
        
        % 保存mat文件
        save(save_file, 'betas_x', 'betas_y', 'betas_z', 'fiber_indices');
        
        disp(['Saved results to: ', save_file]);
    end
end

disp('All processing completed!');

%nohup matlab -nosplash -nodesktop < cosine_centroids.m 1>running.log 2>running.err &