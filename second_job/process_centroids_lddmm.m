%%%%%%%%%%%%%%%%%%
% 处理由generate_centroids_point.py生成的中心束MAT文件，计算每个人的中心纤维到所有人基准线的变形
% 1. 加载每个聚类的所有中心束数据
% 2. 按人员类型分类（DP/YAO为患者，HE为健康人）
% 3. 计算所有人中心纤维的基准线
% 4. 使用LDDMM计算所有人员的中心纤维到基准线的变形
% 5. 保存动量向量和雅可比行列式到MAT文件
% 运行方法：
% 使用垂直基准线 (默认)
% process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate');

% 使用LDDMM迭代基准线
% process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate_centroids');

% 使用直线基准线
% process_centroids_lddmm('LDDMM_dir', 'LDDMM_Registrate_centroid_straight');

% 完整的参数配置
% process_centroids_lddmm(...
%     'base_dir', '/path/to/your/clusters/', ...
%     'LDDMM_dir', 'LDDMM_Registrate_centroids', ...
%     'sigmaV', 10, ...
%     'sigmaW', {40, 20, 10}, ...
%     'gammaR', 0.0005, ...
%     'numCores', 16);
%%%%%%%%%%%%%%%%%%

function process_centroids_lddmm(varargin)
    
    % 解析输入参数
    p = inputParser;
    addParameter(p, 'base_dir', '/data/mzx/Results2/clusters/', @ischar);
    addParameter(p, 'LDDMM_dir', 'LDDMM_Registrate', @ischar);
    addParameter(p, 'sigmaV', 8, @isnumeric);
    addParameter(p, 'sigmaW', {50, 20, 10, 5}, @iscell);
    addParameter(p, 'gammaR', 0.0001, @isnumeric);
    addParameter(p, 'numCores', [], @isnumeric);
    
    parse(p, varargin{:});
    
    base_dir = p.Results.base_dir;
    LDDMM_dir = p.Results.LDDMM_dir;
    sigmaV = p.Results.sigmaV;
    sigmaW = p.Results.sigmaW;
    gammaR = p.Results.gammaR;
    numCores = p.Results.numCores;
    
    % 显示配置信息
    fprintf('=== 配置信息 ===\n');
    fprintf('基础目录: %s\n', base_dir);
    fprintf('LDDMM目录: %s\n', LDDMM_dir);
    fprintf('sigmaV: %.1f\n', sigmaV);
    fprintf('sigmaW: [%s]\n', strjoin(cellfun(@num2str, sigmaW, 'UniformOutput', false), ', '));
    fprintf('gammaR: %.6f\n', gammaR);
    fprintf('================\n\n');
    
    % 根据LDDMM_dir确定基准线类型
    if strcmp(LDDMM_dir, 'LDDMM_Registrate_centroids')
        baseline_type = 'lddmm';
        fprintf('使用基准线类型: LDDMM迭代基准线\n');
    elseif strcmp(LDDMM_dir, 'LDDMM_Registrate_centroid_straight')
        baseline_type = 'straight';
        fprintf('使用基准线类型: 直线基准线\n');
    else
        baseline_type = 'perpendicular';
        fprintf('使用基准线类型: 垂直基准线 (默认)\n');
    end
    
    % 添加LDDMM库路径
    addpath(genpath('/home/mzx/second_job/LDDMM_Currents_and_NormalCycles'));
    
    % 创建并行池
    if isempty(gcp('nocreate'))
        % 确定要使用的核心数
        % 获取所有可用的核心数
        summary = feature('numcores');
        if isempty(numCores)
            numCores = max(64, summary - 10); % 保留10个核心给系统使用
        end
        % numCores = 1;
        if numCores < 1
            numCores = 1;
        end
        fprintf('启动并行池，使用 %d 个内核\n', numCores);
        parpool(numCores);
    end
    
    % 搜索目录中的所有centroids目录
    centroids_dirs = findCentroidDirs(base_dir, 'centroids_avg_points');
    
    % 收集所有需要处理的聚类目录
    all_cluster_dirs = {};
    for i = 1:length(centroids_dirs)
        centroids_path = centroids_dirs{i};
        % fprintf('查找目录中的聚类: %s\n', centroids_path);
        
        % 获取该目录下的所有cluster子目录
        cluster_dirs = dir(fullfile(centroids_path, 'cluster_*'));
        cluster_dirs = cluster_dirs([cluster_dirs.isdir]);
        
        for j = 1:length(cluster_dirs)
            cluster_path = fullfile(centroids_path, cluster_dirs(j).name);
            all_cluster_dirs{end+1} = cluster_path;
        end
    end
    
    fprintf('总共找到 %d 个聚类目录需要处理\n', length(all_cluster_dirs));

    %  并行处理所有聚类目录
    parfor i = 1:length(all_cluster_dirs)
        try
            current_cluster = all_cluster_dirs{i};
            fprintf('[进程 %d] 正在处理聚类目录: %s\n', i, current_cluster);
            processClusterDir(current_cluster, sigmaV, sigmaW, gammaR, LDDMM_dir, baseline_type);
        catch ME
            fprintf('[进程 %d] 处理聚类目录时出错: %s\n错误信息: %s\n', i, all_cluster_dirs{i}, ME.message);
        end
    end


    % 关闭并行池
    delete(gcp('nocreate'));
    
    fprintf('所有聚类处理完成!\n');
end



function centroids_dirs = findCentroidDirs(base_dir, centroids_subdir)
    % 查找所有包含centroids目录的路径
    centroids_dirs = {};
    
    % 获取基础目录下的所有子目录
    category_dirs = dir(base_dir);
    category_dirs = category_dirs([category_dirs.isdir]);
    category_dirs = category_dirs(~ismember({category_dirs.name}, {'.', '..'}));
    
    % 搜索每个分类目录下的centroids目录
    for i = 1:length(category_dirs)
        category_path = fullfile(base_dir, category_dirs(i).name);
        centroids_path = fullfile(category_path, centroids_subdir);
        
        if exist(centroids_path, 'dir')
            centroids_dirs{end+1} = centroids_path;
        end
    end
end

function processClusterDir(cluster_dir, sigmaV, sigmaW, gammaR, LDDMM_dir, baseline_type)
    
    % 处理单个聚类目录
    
    logPrefix = sprintf('[%s] ', datestr(now, 'HH:MM:SS'));
    % fprintf('%s处理聚类目录: %s\n', logPrefix, cluster_dir);
    % fprintf('%s使用基准线类型: %s\n', logPrefix, baseline_type);
    
    % 解析路径信息
    [parent_dir, cluster_name] = fileparts(cluster_dir);
    [category_dir, ~] = fileparts(parent_dir);
    [~, category_name] = fileparts(category_dir);
    
    % 提取聚类标签
    cluster_parts = strsplit(cluster_name, '_');
    if length(cluster_parts) >= 2
        cluster_label = str2double(cluster_parts{2});
    else
        cluster_label = 0;
    end
    
    % 创建输出目录
    output_dir = fullfile(category_dir, LDDMM_dir, cluster_name);
    % fprintf('%s输出目录: %s\n', logPrefix, output_dir);
    if ~exist(output_dir, 'dir')
        % fprintf('%s创建输出目录: %s\n', logPrefix, output_dir);
        mkdir(output_dir);
    end
    
    % 读取该聚类下的所有MAT文件
    mat_files = dir(fullfile(cluster_dir, '*.mat'));
    
    if isempty(mat_files)
        fprintf('%s警告: 聚类 %s 中没有找到MAT文件\n', logPrefix, cluster_name);
        return;
    end
    
    % 收集所有中心纤维数据
    all_centroids = {};
    all_subject_ids = {};
    subject_types = {};
    
    for i = 1:length(mat_files)
        mat_file_path = fullfile(cluster_dir, mat_files(i).name);
        [~, filename, ~] = fileparts(mat_files(i).name);
        subject_id = filename;
        
        try
            centroid_data = load(mat_file_path);
            
            if isfield(centroid_data, 'centroid')
                centroid = double(centroid_data.centroid);
                
                if startsWith(subject_id, 'HE')
                    subject_type = 'healthy';
                elseif startsWith(subject_id, 'DP') || startsWith(subject_id, 'YAO')
                    subject_type = 'patient';
                else
                    subject_type = 'unknown';
                end
                
                all_centroids{end+1} = centroid;
                all_subject_ids{end+1} = subject_id;
                subject_types{end+1} = subject_type;
            end
        catch ME
            fprintf('%s错误: 无法加载MAT文件 %s: %s\n', logPrefix, mat_file_path, ME.message);
        end
    end
    
    if isempty(all_centroids)
        fprintf('%s警告: 聚类 %s 中没有有效的中心纤维数据\n', logPrefix, cluster_name);
        return;
    end
    

    
    baseline_centroids = all_centroids;


    
    % 计算三种不同的基准线并保存
    baselines = struct();

    % 1. LDDMM迭代基准线
    if strcmp(baseline_type, 'lddmm')
        % fprintf('%s计算LDDMM迭代基准线...\n', logPrefix);
        baseline_lddmm = calculateBaseline(baseline_centroids, logPrefix);
        if ~isempty(baseline_lddmm)
            baselines.lddmm = baseline_lddmm;
            saveBaselineToMat(baseline_lddmm, cluster_dir, 'baseline_lddmm.mat', 'LDDMM迭代', logPrefix);
        end
    end
    
    % 2. 直线基准线
    if strcmp(baseline_type, 'straight')
        % fprintf('%s计算直线基准线...\n', logPrefix);
        baseline_straight = calculateBaseline_Straight(baseline_centroids, logPrefix);
        if ~isempty(baseline_straight)
            baselines.straight = baseline_straight;
            saveBaselineToMat(baseline_straight, cluster_dir, 'baseline_straight.mat', '直线', logPrefix);
        end
    end
    
    % 3. 垂直基准线
    if strcmp(baseline_type, 'perpendicular')
        % fprintf('%s计算垂直基准线...\n', logPrefix);
        baseline_perpendicular = calculateBaseline_Straight2(baseline_centroids, logPrefix, output_dir);
        if ~isempty(baseline_perpendicular)
            baselines.perpendicular = baseline_perpendicular;
            saveBaselineToMat(baseline_perpendicular, cluster_dir, 'baseline_perpendicular.mat', '垂直', logPrefix);
        end
    end
    
    % 保存所有基准线对比文件
    if ~isempty(fieldnames(baselines))
        comparison_data = struct();
        comparison_data.baselines = baselines;
        comparison_data.all_centroids = all_centroids;
        comparison_data.all_subject_ids = {all_subject_ids{:}};
        comparison_data.subject_types = {subject_types{:}};
        comparison_data.cluster_info = struct('category', category_name, 'cluster_label', cluster_label);
        
        comparison_file = fullfile(output_dir, 'baselines_comparison.mat');
        save(comparison_file, 'comparison_data');
        fprintf('%s已保存基准线对比文件: %s\n', logPrefix, comparison_file);
    end
    
    % 根据baseline_type确定使用哪种基准线
    if strcmp(baseline_type, 'lddmm') && isfield(baselines, 'lddmm')
        baseline_fiber = baselines.lddmm;
    elseif strcmp(baseline_type, 'straight') && isfield(baselines, 'straight')
        baseline_fiber = baselines.straight;
    elseif isfield(baselines, 'perpendicular')
        baseline_fiber = baselines.perpendicular;
    else
        fprintf('%s错误: 无法找到指定的基准线类型 %s\n', logPrefix, baseline_type);
        return;
    end
    
    fprintf('%s使用 %s 基准线进行LDDMM计算\n', logPrefix, baseline_type);
    
    % 计算LDDMM变形结果
    lddmm_results = struct();
    lddmm_results.cluster_info = struct('category', category_name, 'cluster_label', cluster_label);
    lddmm_results.baseline_fiber = baseline_fiber;
    lddmm_results.baseline_type = baseline_type;
    lddmm_results.params = struct('sigmaV', sigmaV, 'sigmaW', {sigmaW}, 'gammaR', gammaR);
    lddmm_results.subjects = struct();
    
    % 处理每个人员的数据
    for i = 1:length(all_centroids)
        subject_id = all_subject_ids{i};
        subject_centroid = all_centroids{i};
        subject_type = subject_types{i};
        
        [momenta, jacobian_det, jacobian_stats, momentum_amplitude, ...
            momentum_polar_angle, momentum_azimuthal_angle] = ...
            computeLDDMMToBaseline(subject_centroid, baseline_fiber, sigmaV, sigmaW, gammaR, subject_id);
        
        subject_result = struct();
        subject_result.subject_id = subject_id;
        subject_result.subject_type = subject_type;
        subject_result.centroid = subject_centroid;
        subject_result.momenta = momenta;
        subject_result.jacobian_det = jacobian_det;
        subject_result.jacobian_stats = jacobian_stats;
        subject_result.momentum_amplitude = momentum_amplitude;
        subject_result.momentum_polar_angle = momentum_polar_angle;
        subject_result.momentum_azimuthal_angle = momentum_azimuthal_angle;
        
        safe_subject_id = matlab.lang.makeValidName(subject_id);
        lddmm_results.subjects.(safe_subject_id) = subject_result;
    end
    
    % 保存LDDMM结果
    results_file = fullfile(output_dir, sprintf('%s_%s_baseline_lddmm_results.mat', ...
                           category_name, cluster_name));
    save(results_file, 'lddmm_results');
    
    fprintf('%s已保存聚类 %s 的LDDMM结果到: %s\n', logPrefix, cluster_name, results_file);
end



function saveBaselineToMat(baseline_fiber, output_dir, filename, baseline_type, logPrefix)
    % 保存基准线到MAT文件
    
    baseline_data = struct();
    baseline_data.baseline_fiber = baseline_fiber;
    baseline_data.baseline_type = baseline_type;
    baseline_data.n_points = size(baseline_fiber, 1);
    
    % 计算基准线的基本统计信息
    baseline_data.stats = struct();
    baseline_data.stats.length = calculateFiberLength(baseline_fiber);
    baseline_data.stats.start_point = baseline_fiber(1, :);
    baseline_data.stats.end_point = baseline_fiber(end, :);
    baseline_data.stats.center_point = mean(baseline_fiber, 1);
    baseline_data.stats.bounding_box = [min(baseline_fiber, [], 1); max(baseline_fiber, [], 1)];
    
    output_path = fullfile(output_dir, filename);
    save(output_path, 'baseline_data');
    
    fprintf('%s已保存%s基准线到: %s\n', logPrefix, baseline_type, output_path);
    fprintf('%s  基准线长度: %.2f mm, 点数: %d\n', logPrefix, baseline_data.stats.length, baseline_data.n_points);
end

function fiber_length = calculateFiberLength(fiber)
    % 计算纤维长度
    if size(fiber, 1) < 2
        fiber_length = 0;
        return;
    end
    
    distances = sqrt(sum(diff(fiber, 1, 1).^2, 2));
    fiber_length = sum(distances);
end

function baseline_fiber = calculateBaseline(all_centroids, logPrefix)
    % 使用LDDMM逐步迭代计算所有人中心纤维的基准线
    
    if isempty(all_centroids)
        baseline_fiber = [];
        return;
    end
    
    % 如果只有一个人，直接使用其纤维
    if length(all_centroids) == 1
        baseline_fiber = all_centroids{1};
        fprintf('%s使用单个人纤维作为基准线\n', logPrefix);
        return;
    end
    
    
    
    % LDDMM参数设置
    sigmaV_baseline = 15;  % 基准线计算的核宽度
    sigmaW_baseline = {50, 20, 10, 5};  % 多尺度核宽度
    gammaR_baseline = 0.0001;  % gammaR参数
    
    % 创建核函数
    kerV = ScalarMexKernel('Sum4Cauchy', sigmaV_baseline);
    
    % 将第一个人的纤维设置为初始质心（基准线）
    baseline_fiber = all_centroids{1};
    count_sub_barycenter = 1;  % 质心计数器
    
    % fprintf('%s开始使用LDDMM迭代计算基准线，共 %d 个所有人纤维\n', logPrefix, length(all_centroids));
    
    % 用逐步迭代的方法计算纤维束的质心形状
    for i = 2:length(all_centroids)  % 从第2个人开始
        current_fiber = all_centroids{i};
        
        % fprintf('%s处理第 %d 个人纤维\n', logPrefix, i);
        
        % 初始化配准过程
        q0 = baseline_fiber;  % 使用当前基准线作为初始点
        p0 = zeros(size(q0));  % 初始化动量向量为零
        
        % 创建配准和优化对象
        H = HamiltSys(kerV, size(baseline_fiber, 1), size(baseline_fiber, 2));
        DM = DiffeoMatch(H, gammaR_baseline);
        OD = OptimDiffeo(DM);
        
        % 执行多尺度配准
        for kk = 1:length(sigmaW_baseline)
            % kerW = ScalarMexKernel('Sum4Cauchy', sigmaW_baseline{kk});
            
            % 设置优化选项
            OD.SetOptimOption('HessUpdate', 'lbfgs');
            OD.SetOptimOption('TolFun', 1e-8);
            OD.SetOptimOption('TolX', 1e-8);
            OD.SetOptimOption('MaxIter', 100);
            OD.SetOptimOption('Display', 'off');
            
            % 将目标添加到配准对象中
            DM.AddTarget(TargetLandmarks(baseline_fiber, current_fiber));
            
            % 通过动量向量进行优化
            p0 = OD.Optimize_onlymom(p0, q0);
        end
        
        % 保存当前的配准结果
        phi = struct();
        phi.H = H;  % 保存哈密顿系统
        phi.p0 = p0;  % 保存动量向量
        phi.q0 = q0;  % 保存初始顶点
        phi.dist = sqrt(H.Energy(p0, q0, 1));  % 计算配准距离
        
        count_sub_barycenter = count_sub_barycenter + 1;  % 增加质心计数器
        
        % 通过流计算更新后的基准线
        [PhiS, ~] = H.Flow(q0, p0, q0, 0, 1/count_sub_barycenter);  % 按当前质心计数器比例进行流动
        baseline_fiber = PhiS;  % 更新基准线的顶点位置
        
        % fprintf('%s第 %d 个纤维配准完成，配准距离: %.4f\n', logPrefix, i, phi.dist);
    end
    
    % fprintf('%s使用LDDMM迭代方法计算基准线完成，共处理 %d 个人纤维\n', logPrefix, length(all_centroids));
end



function baseline_fiber = calculateBaseline_Straight(all_centroids, logPrefix)
    % 计算所有人中心纤维的直线基准线
    
    if isempty(all_centroids)
        baseline_fiber = [];
        return;
    end
    
    % 收集所有所有人纤维的起点和终点
    all_start_points = [];
    all_end_points = [];
    
    for i = 1:length(all_centroids)
        fiber = all_centroids{i};
        all_start_points = [all_start_points; fiber(1, :)];
        all_end_points = [all_end_points; fiber(end, :)];
    end
    
    % 计算平均起点和终点
    avg_start = mean(all_start_points, 1);
    avg_end = mean(all_end_points, 1);
    
    % 生成直线基准（与第一个纤维相同的点数）
    n_points = size(all_centroids{1}, 1);
    baseline_fiber = zeros(n_points, 3);
    
    for i = 1:n_points
        t = (i-1) / (n_points-1);  % 参数从0到1
        baseline_fiber(i, :) = avg_start + t * (avg_end - avg_start);
    end
    
    fprintf('%s使用 %d 个所有人纤维计算的直线基准\n', logPrefix, length(all_centroids));
end

function baseline_fiber = calculateBaseline_Straight2(all_centroids, logPrefix, output_dir)
    % 计算所有人中心纤维的垂直基准线
    % 使用每条纤维中点的切线的平均方向作为法向量，所有中点平均值作为平面中心
    
    if isempty(all_centroids)
        baseline_fiber = [];
        return;
    end
    
    if length(all_centroids) == 1
        % 如果只有一个人，使用其纤维中点的切线方向生成基准线
        fiber = all_centroids{1};
        midpoint_idx = ceil(size(fiber, 1) / 2);
        
        % 计算中点切线方向
        if midpoint_idx > 1 && midpoint_idx < size(fiber, 1)
            tangent_direction = fiber(midpoint_idx + 1, :) - fiber(midpoint_idx - 1, :);
        else
            tangent_direction = fiber(end, :) - fiber(1, :);
        end
        tangent_direction = tangent_direction / norm(tangent_direction);
        
        % 使用纤维中点
        plane_center = fiber(midpoint_idx, :);
        
        baseline_fiber = generatePerpendicularBaseline(fiber, tangent_direction, plane_center);
        fprintf('%s使用单个人纤维中点切线生成基准线\n', logPrefix);
        return;
    end
    
    % 收集所有人纤维的中点切线方向和中点位置
    midpoint_tangents = [];  % 中点切线方向
    midpoint_positions = []; % 中点位置
    
    for i = 1:length(all_centroids)
        fiber = all_centroids{i};
        
        % 找到中点索引
        midpoint_idx = ceil(size(fiber, 1) / 2);
        
        % fprintf('%s第 %d 个人纤维中点索引: %d\n', logPrefix, i, midpoint_idx);
        
        % 计算中点切线方向
        if midpoint_idx > 1 && midpoint_idx < size(fiber, 1)
            % 使用中点前后的点来估计切线
            tangent_direction = fiber(midpoint_idx + 1, :) - fiber(midpoint_idx - 1, :);
        else
            % 如果中点在端点，则使用整体方向
            tangent_direction = fiber(end, :) - fiber(1, :);
        end
        tangent_direction = tangent_direction / norm(tangent_direction);  % 归一化
        
        % 获取中点位置
        midpoint_position = fiber(midpoint_idx, :);

        % fprintf('%s纤维的中点位置: [%.3f, %.3f, %.3f]\n', logPrefix, midpoint_position);
        % fprintf('%s纤维的中点切线: [%.3f, %.3f, %.3f]\n', logPrefix, tangent_direction);
        
        midpoint_tangents = [midpoint_tangents; tangent_direction];
        midpoint_positions = [midpoint_positions; midpoint_position];
    end
    
    % 计算平均中点位置作为平面中心
    plane_center = mean(midpoint_positions, 1);
    
    % 计算平均切线方向作为法向量
    mean_tangent = mean(midpoint_tangents, 1);
    optimal_normal = mean_tangent / norm(mean_tangent);  
    
    % fprintf('%s计算得到平均切线方向(法向量): [%.3f, %.3f, %.3f]\n', logPrefix, optimal_normal);
    % fprintf('%s计算得到平均中点位置(平面中心): [%.3f, %.3f, %.3f]\n', logPrefix, plane_center);
    
    % 验证法向量与每条纤维切线的一致性
    angles = [];
    for i = 1:size(midpoint_tangents, 1)
        angle = acos(abs(dot(midpoint_tangents(i, :), optimal_normal)));
        angles = [angles; rad2deg(angle)];
    end
    
    % fprintf('%s法向量与纤维切线的平均夹角: %.2f度\n', logPrefix, mean(angles));
    
    % 生成垂直基准线
    baseline_fiber = generatePerpendicularBaselineFromPlane(optimal_normal, plane_center, ...
                                                          all_centroids, logPrefix);
    
    % 保存平面为NIfTI文件
    reference_nii_path = '/data/mzx/data/MDD_dataset/DP037/registrate/T1_in_TEMPLATE.nii';
    
    % 确保输出目录存在
    savePlaneAsNifti(optimal_normal, plane_center, reference_nii_path, output_dir, logPrefix);
    
    fprintf('%s使用 %d 个人纤维中点切线计算的垂直基准线\n', logPrefix, length(all_centroids));
end

function [optimal_normal, plane_center] = findOptimalPerpendicularPlane(fiber_directions, mean_center, logPrefix)
    % 找到与纤维方向垂直的平面
    % 平面垂直于纤维意味着平面的法向量与纤维方向平行
    

    mean_fiber_direction = mean(fiber_directions, 1);
    optimal_normal = mean_fiber_direction / norm(mean_fiber_direction);
    
    
    plane_center = mean_center;
    
    fprintf('%s找到与纤维垂直的平面法向量: [%.3f, %.3f, %.3f]\n', logPrefix, optimal_normal);
    fprintf('%s平面中心点: [%.3f, %.3f, %.3f]\n', logPrefix, plane_center);
    
    % 验证平面与纤维的垂直性
    % 计算法向量与纤维方向的夹角（应该接近0度，表示平行）
    angles = [];
    for i = 1:size(fiber_directions, 1)
        angle = acos(abs(dot(fiber_directions(i, :), optimal_normal)));
        angles = [angles; rad2deg(angle)];
    end
    
    % 计算平面与纤维的夹角
    plane_fiber_angles = 90 - angles;  % 平面与纤维的夹角
    
    fprintf('%s平面法向量与纤维方向的平均夹角: %.2f度 (理想值: 0度)\n', logPrefix, mean(angles));
    fprintf('%s平面与纤维的平均夹角: %.2f度 (理想值: 90度，表示平面与纤维垂直)\n', logPrefix, mean(plane_fiber_angles));
    
    % 检查是否达到垂直要求
    if mean(plane_fiber_angles) > 85
        fprintf('%s✓ 平面与纤维几乎垂直，偏差仅 %.2f度\n', logPrefix, 90 - mean(plane_fiber_angles));
    else
        fprintf('%s! 警告：平面与纤维的垂直度不够，偏差 %.2f度\n', logPrefix, 90 - mean(plane_fiber_angles));
    end
end

function baseline_fiber = generatePerpendicularBaselineFromPlane(normal, plane_center, all_centroids, logPrefix)
    % 在垂直平面上生成基准线
    
    % 计算所有纤维的边界框以确定基准线长度
    all_points = [];
    for i = 1:length(all_centroids)
        all_points = [all_points; all_centroids{i}];
    end
    
    % 计算点云的范围
    min_coords = min(all_points, [], 1);
    max_coords = max(all_points, [], 1);
    fiber_extent = norm(max_coords - min_coords);
    
    % 基准线长度设为纤维范围的
    baseline_length = fiber_extent;
    
    % 使用第一个纤维的点数作为基准线的点数
    n_points = size(all_centroids{1}, 1);
    
    % 在法向量方向上生成基准线
    baseline_fiber = zeros(n_points, 3);
    
    % 基准线从平面中心开始，沿法向量方向延伸
    start_point = plane_center - (baseline_length / 2) * normal;
    end_point = plane_center + (baseline_length / 2) * normal;
    
    % 生成等间距的点
    for i = 1:n_points
        t = (i - 1) / (n_points - 1);
        baseline_fiber(i, :) = start_point + t * (end_point - start_point);
    end
    
    fprintf('%s生成垂直基准线，长度: %.2f\n', logPrefix, baseline_length);
    fprintf('%s基准线起点: [%.3f, %.3f, %.3f]\n', logPrefix, baseline_fiber(1, :));
    fprintf('%s基准线终点: [%.3f, %.3f, %.3f]\n', logPrefix, baseline_fiber(end, :));
end

function baseline_fiber = generatePerpendicularBaseline(fiber, optimal_normal, plane_center)
    % 为单个纤维生成穿过平面中心、沿法向量方向的基准线
    % 
    % 输入参数:
    %   fiber - 纤维数据 [n×3]
    %   optimal_normal - 平面法向量 [1×3] (可选，如果未提供则计算)
    %   plane_center - 平面中心点 [1×3] (可选，如果未提供则使用纤维中心)
    
    % 如果没有提供法向量，则使用纤维的主方向
    if nargin < 2 || isempty(optimal_normal)
        main_direction = fiber(end, :) - fiber(1, :);
        optimal_normal = main_direction / norm(main_direction);
    end
    
    % 如果没有提供平面中心，则使用纤维的中心点
    if nargin < 3 || isempty(plane_center)
        plane_center = mean(fiber, 1);
    end
    
    % 计算基准线长度
    fiber_length = norm(fiber(end, :) - fiber(1, :));
    baseline_length = fiber_length;
    
    % 生成基准线 - 穿过平面中心，沿法向量方向
    n_points = size(fiber, 1);
    baseline_fiber = zeros(n_points, 3);
    
    % 基准线从平面中心开始，沿法向量方向延伸
    start_point = plane_center - (baseline_length / 2) * optimal_normal;
    end_point = plane_center + (baseline_length / 2) * optimal_normal;
    
    % 生成等间距的点，形成直线
    for i = 1:n_points
        t = (i - 1) / (n_points - 1);  % 参数从0到1
        baseline_fiber(i, :) = start_point + t * (end_point - start_point);
    end
end

function savePlaneAsNifti(optimal_normal, plane_center, reference_nii_path, output_dir, logPrefix)
    % 将垂直平面保存为NIfTI格式文件
    
    try
        % 添加read和write函数的路径
        addpath('/home/mzx/second_job/nii_divide/');
        
        % 读取参考NIfTI文件获取头信息
        if exist(reference_nii_path, 'file')
            [ref_hdr, ~] = read(reference_nii_path);
            fprintf('%s使用参考文件: %s\n', logPrefix, reference_nii_path);
        else
            error('参考NIfTI文件不存在: %s', reference_nii_path);
        end
        
        % 获取图像尺寸
        img_size = ref_hdr.dim.dim(2:4);  % [x, y, z] 图像尺寸
        
        % 获取仿射变换矩阵
        % NIfTI使用srow或qform来定义体素到世界坐标的变换
        if ref_hdr.hist.sform_code > 0
            % 使用srow矩阵
            affine_matrix = [ref_hdr.hist.srow_x; ref_hdr.hist.srow_y; ref_hdr.hist.srow_z; 0 0 0 1];
        elseif ref_hdr.hist.qform_code > 0
            % 使用qform参数构建矩阵
            % 这里需要从quaternion参数构建变换矩阵
            % 为简化，我们使用pixdim和qoffset
            voxel_size = ref_hdr.dim.pixdim(2:4);
            qoffset = [ref_hdr.hist.qoffset_x, ref_hdr.hist.qoffset_y, ref_hdr.hist.qoffset_z];
            affine_matrix = [diag(voxel_size), qoffset'; 0 0 0 1];
        else
            % 使用简单的对角矩阵
            voxel_size = ref_hdr.dim.pixdim(2:4);
            affine_matrix = [diag(voxel_size), [0; 0; 0]; 0 0 0 1];
        end
        
        % 创建与参考图像相同大小的空白图像
        plane_img = zeros(img_size, 'single');
        
        % 平面厚度（毫米）
        plane_thickness = 2.0;
        
        % fprintf('%s开始生成平面图像，图像尺寸: [%d, %d, %d]\n', logPrefix, img_size);
        % fprintf('%s平面中心: [%.2f, %.2f, %.2f], 法向量: [%.3f, %.3f, %.3f]\n', ...
        %         logPrefix, plane_center, optimal_normal);
        
        % 遍历所有体素
        for i = 1:img_size(1)
            for j = 1:img_size(2)
                for k = 1:img_size(3)
                    % 体素坐标（从0开始，NIfTI约定）
                    voxel_coord_homogeneous = [i-1; j-1; k-1; 1];
                    
                    % 使用仿射变换矩阵将体素坐标转换为世界坐标
                    world_coord_homogeneous = affine_matrix * voxel_coord_homogeneous;
                    world_coord = world_coord_homogeneous(1:3)';
                    
                    % 计算点到平面的距离
                    distance_to_plane = abs(dot(world_coord - plane_center, optimal_normal));
                    
                    % 如果距离小于平面厚度的一半，则标记为平面
                    if distance_to_plane <= plane_thickness / 2
                        plane_img(i, j, k) = 1;
                    end
                end
            end
            
            % 显示进度
            % if mod(i, 20) == 0
            %     fprintf('%s处理进度: %d/%d\n', logPrefix, i, img_size(1));
            % end
        end
        
        % 创建新的NIfTI头信息
        plane_hdr = ref_hdr;  % 复制参考文件的头信息
        
        % 更新数据类型信息
        plane_hdr.dim.datatype = 16;  % float32
        plane_hdr.dim.bitpix = 32;
        
        % 生成输出文件名
        output_filename = fullfile(output_dir, sprintf('perpendicular_plane.nii'));
        
        % 保存NIfTI文件
        write(plane_hdr, plane_img, output_filename);
        
        fprintf('%s平面NIfTI文件已保存: %s\n', logPrefix, output_filename);
        fprintf('%s平面中包含 %d 个体素\n', logPrefix, sum(plane_img(:) > 0));
        
    catch ME
        fprintf('%s错误: 保存平面NIfTI文件失败: %s\n', logPrefix, ME.message);
        fprintf('%s错误详情: %s\n', logPrefix, getReport(ME));
    end
end





function [momenta, jacobian_det, jacobian_stats, momentum_amplitude, ...
          momentum_polar_angle, momentum_azimuthal_angle] = ...
    computeLDDMMToBaseline(subject_centroid, baseline_fiber, sigmaV, sigmaW, gammaR, subject_id)
    % 计算从人员中心纤维到基准线的LDDMM变形
    
    % 设置源点和初始动量
    q0 = subject_centroid;
    p0 = zeros(size(q0));

    %  % 我们使用曲线点集包围盒(bounding box)的对角线长度作为其整体尺寸的估计。
    % 这种方法对曲线的形状和在空间中的朝向不敏感，非常稳健。
    % 计算基准线的包围盒对角线长度
    baseline_bbox = [min(baseline_fiber, [], 1); max(baseline_fiber, [], 1)];
    baseline_extent = norm(baseline_bbox(2, :) - baseline_bbox(1, :));
    % 计算sigmaV的值，基于包围盒对角线长度

    sigmaV = baseline_extent * 0.15;
    % fprintf('计算LDDMM变形: 使用sigmaV=%.2f\n', sigmaV);
    
    % 创建核函数

    kerV = ScalarMexKernel('Sum4Cauchy', sigmaV);

    
    % 创建配准和优化对象
    H = HamiltSys(kerV, size(q0, 1), size(q0, 2));
    DM = DiffeoMatch(H, gammaR);
    OD = OptimDiffeo(DM);
    
    % 执行多尺度配准
    for kk = 1:length(sigmaW)
        
        kerW = ScalarMexKernel('Sum4Cauchy', sigmaW{kk});

        % H = HamiltSys(kerW, size(q0, 1), size(q0, 2));
        % DM = DiffeoMatch(H, gammaR);
        % OD = OptimDiffeo(DM);
        
        OD.SetOptimOption('HessUpdate', 'lbfgs');
        OD.SetOptimOption('TolFun', 1e-8);
        OD.SetOptimOption('TolX', 1e-8);
        OD.SetOptimOption('MaxIter', 100);
        OD.SetOptimOption('Display', 'off');
        
        DM.AddTarget(TargetLandmarks(q0, baseline_fiber));
        p0 = OD.Optimize_onlymom(p0, q0);
    end
    
    % 使用新的calculateJacobian函数计算雅可比行列式
    % fprintf('使用积分散度方法计算雅可比行列式...\n');
    

    % 调用独立的calculateJacobian函数
    [jacobian_det, q_final, ~] = calculateJacobian(p0, q0, H);
    % jacobian_det = calculateJacobian_FD(p0, q0, H);
    % q_final = H.Flow(q0, p0, q0, 0, 1);
    

    % fprintf('雅可比行列式计算完成\n');
    % fprintf('雅可比行列式统计: 均值=%.4f, 标准差=%.4f, 范围=[%.4f, %.4f]\n', ...
    %         mean(jacobian_det), std(jacobian_det), min(jacobian_det), max(jacobian_det));
    
    % 验证最终位置与Flow方法的一致性
    [q_final_flow, ~] = H.Flow(q0, p0, q0, 0, 1);
    position_error = norm(q_final - q_final_flow, 'fro');
    % fprintf('位置验证误差: %.6e (应该接近零)\n', position_error);

    jacobian_stats = struct();
    jacobian_stats.mean = mean(jacobian_det);
    jacobian_stats.std = std(jacobian_det);
    jacobian_stats.min = min(jacobian_det);
    jacobian_stats.max = max(jacobian_det);
    jacobian_stats.median = median(jacobian_det);
    jacobian_stats.q25 = quantile(jacobian_det, 0.25);
    jacobian_stats.q75 = quantile(jacobian_det, 0.75);
    

    
    % 计算动量向量的球面坐标
    [momentum_amplitude, momentum_polar_angle, momentum_azimuthal_angle] = calculateMomentumSpherical(p0);
    
    % 返回动量向量
    momenta = p0;



end


function [amplitude, polar_angle, azimuthal_angle] = calculateMomentumSpherical(p0)
    % calculateMomentumSpherical - 计算动量向量的球面坐标表示
    % 包括振幅（形变量）、极角和方位角
    %
    % 输入参数:
    %   p0 - 动量向量 [n×d]，n为点数，d为维度(通常为3)
    %
    % 输出参数:
    %   amplitude - 振幅，即向量范数 [n×1]
    %   polar_angle - 极角，与平均向量的夹角 [n×1]
    %   azimuthal_angle - 方位角 [n×1]
    
    % 获取点的数量
    n_points = size(p0, 1);
    
    % 初始化存储球面坐标的数组
    amplitude = zeros(n_points, 1);
    polar_angle = zeros(n_points, 1);
    azimuthal_angle = zeros(n_points, 1);
    
    % 对每个点计算球面坐标
    for point_idx = 1:n_points
        % 当前点的动量向量
        current_vector = p0(point_idx, :);
        
        % 振幅 - 向量的范数 (表示形变量)
        amplitude(point_idx) = norm(current_vector);
        
        % 如果向量接近零，则角度设为零
        if amplitude(point_idx) < 1e-10
            polar_angle(point_idx) = 0;
            azimuthal_angle(point_idx) = 0;
            continue;
        end
        
        % 创建参考向量v2和v3，用于计算方位角
        v1 = current_vector;  % 对于单个样本，v1就是当前向量
        v2 = v1 + [1, 1, 1];
        
        % 计算v3 = v1 × v2 (叉积)
        v3 = cross(v1, v2);
        
        % 确保v3非零
        if norm(v3) < 1e-10
            % 如果v1和v2几乎平行，选择另一个向量
            v2 = v1 + [1, 0, 0];
            v3 = cross(v1, v2);
            
            % 再次检查
            if norm(v3) < 1e-10
                v2 = v1 + [0, 1, 0];
                v3 = cross(v1, v2);
            end
        end
        
        % 归一化v1和v3
        v1_norm = v1 / norm(v1);
        v3_norm = v3 / norm(v3);
        
        % 计算极角 - 向量与v1的夹角
        cos_polar = dot(current_vector, v1_norm) / amplitude(point_idx);
        % 确保cos_polar在[-1, 1]范围内，避免数值误差
        cos_polar = min(max(cos_polar, -1), 1);
        polar_angle(point_idx) = acos(cos_polar);
        
        % 计算方位角 - 向量在垂直于v1的平面上与v3的夹角
        % 首先计算向量在该平面上的投影
        projection = current_vector - dot(current_vector, v1_norm) * v1_norm;
        proj_norm = norm(projection);
        
        % 如果投影几乎为零，则方位角设为零
        if proj_norm < 1e-10
            azimuthal_angle(point_idx) = 0;
            continue;
        end
        
        % 计算投影与v3的夹角的余弦
        cos_azimuthal = dot(projection, v3_norm) / proj_norm;
        cos_azimuthal = min(max(cos_azimuthal, -1), 1);
        
        % 方位角需要考虑象限，需要确定符号
        % 计算投影叉乘v3的方向与v1的点积符号
        cross_proj_v3 = cross(projection, v3_norm);
        sign_factor = sign(dot(cross_proj_v3, v1_norm));
        
        % 根据符号确定方位角
        azimuthal_angle(point_idx) = sign_factor * acos(cos_azimuthal);
    end
end

