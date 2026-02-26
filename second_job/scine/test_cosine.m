%%%%%%%%%%%%%%%5
% 获取流线的余弦级数
% 1. 参数化流线
% 2. 使用余弦级数表示流线
% 3. 绘制原始流线和重建流线
% 4. 保存系数和标签
% 5. 合并所有结果并保存

addpath('/home/mzx');
addpath('/data/mzx');
addpath('/data/mzx/testline');
% 初始化并行计算池
if isempty(gcp('nocreate'))
    parpool('local', 6); % 默认使用最大可用核心数，也可以指定核心数：parpool('local', 4)
end

% 假设你有多个.mat文件，每个文件包含不同的流线数据
input_dir = '/data/mzx/testline';  % 指定.mat文件所在目录
mat_files = dir(fullfile(input_dir, '*.mat'));  % 获取所有.mat文件

% 仅使用前5个.mat文件
mat_files = mat_files(1:5);

% 创建用于并行计算的临时存储变量
betas_x_cell = cell(length(mat_files), 1);
betas_y_cell = cell(length(mat_files), 1);
betas_z_cell = cell(length(mat_files), 1);
labels_cell = cell(length(mat_files), 1);
files_cell = cell(length(mat_files), 1); 

disp('Start processing files...');

% 使用parfor进行并行处理文件
parfor file_idx = 1:length(mat_files)
    % 初始化当前文件的存储变量
    current_betas_x = [];
    current_betas_y = [];
    current_betas_z = [];
    current_labels = {};
    current_files = {};
    
    disp(mat_files(file_idx).name);
    % 加载每个.mat文件
    mat_file_path = fullfile(input_dir, mat_files(file_idx).name);
    clusters = load(mat_file_path);  % 加载流线数据
    cluster_names = fieldnames(clusters);  % 获取所有流线的名称字段
    
    % 获取流线数据
    for idx = 1:length(cluster_names)
        tract = clusters.(cluster_names{idx})';  % 提取当前流线并转置
        
        % 参数化
        [arc_length, para] = parameterize_arclength(tract);
        
        % 使用傅里叶级数对轨迹进行余弦表示
        [wfs, beta] = WFS_tracts_2(tract, para, 9, 0);
        
        % 存储系数
        current_betas_x = [current_betas_x; beta(1:10, 1)'];
        current_betas_y = [current_betas_y; beta(1:10, 2)'];
        current_betas_z = [current_betas_z; beta(1:10, 3)'];

        % 保存标识符
        label = [mat_files(file_idx).name, '_Streamline_', num2str(idx)];
        current_labels{end+1} = label;
        current_files{end+1} = {mat_files(file_idx).name, num2str(idx)};
        
        % 每一万次打印一次（注意：在并行计算中，打印可能会混乱）
        % fprintf('File %d, Processing streamline %d\n', file_idx, idx);
        if mod(idx, 10000) == 0
            fprintf('File %d, Processing streamline %d\n', file_idx, idx);
        end
    end
    
    
    % 将当前文件的结果存储到对应的cell数组中
    betas_x_cell{file_idx} = current_betas_x;
    betas_y_cell{file_idx} = current_betas_y;
    betas_z_cell{file_idx} = current_betas_z;
    labels_cell{file_idx} = current_labels;
    files_cell{file_idx} = current_files;
    disp('##########################################');
    disp('##########################################');
    disp('##########################################');
    fprintf('Completed processing file %d\n', file_idx);  % 打印当前文件处理完成
end

% 合并所有结果
all_betas_x = vertcat(betas_x_cell{:});
all_betas_y = vertcat(betas_y_cell{:});
all_betas_z = vertcat(betas_z_cell{:});
all_labels = horzcat(labels_cell{:});
all_files = horzcat(files_cell{:});

% 保存结果
save('/data/mzx/testline/cosine/all_betas_with_labels.mat', 'all_betas_x', 'all_betas_y', 'all_betas_z', 'all_labels', 'all_files');
disp('All coefficients and labels saved to all_betas_with_labels.mat');

% 关闭并行池（可选）
delete(gcp('nocreate'));

%%nohup matlab -nosplash -nodesktop < test_cosine.m 1>running.log 2>running.err &