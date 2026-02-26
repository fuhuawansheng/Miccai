function [jacobian_det, q_final, p_final] = calculateJacobian(p0, q0, H)
% calculateJacobian - 使用积分速度场散度方法计算LDDMM的雅可比行列式
%
% 用法:
%   [jacobian_det, q_final, p_final] = calculateJacobian(p0, q0, H);
%
% 输入参数:
%   p0 - 初始动量向量 [n×d]
%   q0 - 初始点坐标 [n×d]
%   H  - 一个由 HamiltSys.m 创建的哈密顿系统对象
%
% 输出参数:
%   jacobian_det - 每个点的雅可比行列式 [n×1]
%   q_final      - 点在 t=1 时的最终位置 [n×d]
%   p_final      - 点在 t=1 时的最终动量 [n×d]

    % 1. 从H对象中提取必要的组件和信息
    h_funs = functions(H.Shoot);
    h_workspace = h_funs.workspace{1};

    ker = h_workspace.ker;
    solver = h_workspace.solver;
    odesettings = h_workspace.odesettings;
    [n, d] = H.GetDims();

    % 检查传入的 p0, q0 维度是否与 H 对象匹配
    if size(q0, 1) ~= n || size(q0, 2) ~= d || ...
       size(p0, 1) ~= n || size(p0, 2) ~= d
        error('Dimensions of p0/q0 do not match the dimensions set in the HamiltSys object H.');
    end
    
    % 从ker对象获取核函数参数
    ker_funs = functions(ker.Eval);
    ker_workspace = ker_funs.workspace{1};

    try
        % 获取sigma和weight数组
        if isfield(ker_workspace, 'sigma') && isfield(ker_workspace, 'weight')
            sigma_array = ker_workspace.sigma;
            weight_array = ker_workspace.weight;
        else
            error('Could not find sigma and weight arrays in kernel object.');
        end
        
    catch
        error('Could not retrieve kernel parameters from the kernel object.');
    end

    % 2. 设置初始条件
    log_det_J0 = zeros(n, 1); % 在t=0时, J是单位阵, det(J)=1, log(det(J))=0
    Y0 = [p0(:); q0(:); log_det_J0]; % 组合状态向量 [p; q; log_det_J]

    % 3. 定义并求解增强的ODE系统
    t_span = [0, 1];
    ode_system_handle = @(t, Y) ode_system_with_divergence(t, Y, ker, n, d, sigma_array, weight_array);
    [~, Y_solution] = solver(ode_system_handle, t_span, Y0, odesettings);

    % 4. 提取并返回结果
    Y_final = Y_solution(end, :)';
    [p_final_vec, q_final_vec, log_det_J_final] = split_state_vector(Y_final, n, d);
    
    p_final = reshape(p_final_vec, n, d);
    q_final = reshape(q_final_vec, n, d);
    jacobian_det = exp(log_det_J_final);

end


% --- 嵌套函数: 定义ODE系统 ---
function dY_dt = ode_system_with_divergence(~, Y, ker, n, d, sigma_array, weight_array)
    % 1. 从状态向量 Y 中恢复 p, q
    [p_vec, q_vec, ~] = split_state_vector(Y, n, d);
    p = reshape(p_vec, n, d);
    q = reshape(q_vec, n, d);

    % 2. 计算 p 和 q 的导数 (标准哈密顿方程)
    ker.Precomp(q);
    pdot = -.5 * ker.Grad_Precomp(p, p);
    qdot = ker.Eval_Precomp(p);

    % 3. 计算 d(log_det_J)/dt = div(v(q))
    d_log_det_J_dt = zeros(n, 1);
    
    % 计算所有点对的距离平方
    sq_dists = pdist2(q, q, 'squaredeuclidean');
    
    for i = 1:n
        x_i = q(i, :);
        diffs = x_i - q; % (n x d) 矩阵，表示 x_i - q_j
        dot_prods = sum(diffs .* p, 2); % (n x 1) 向量，表示 (x_i - q_j) · p_j
        
        % Cauchy核的散度公式: K(x,y) = 1/(1 + ||x-y||²/σ²)
        % 速度场的定义: v(x) = Σⱼ K(x, qⱼ) * pⱼ
        % 速度场的散度: div v(x) = ∇ · v(x) = Σᵢ ∂vᵢ/∂xᵢ
        % 散度: div v(x) = -2/σ² * Σⱼ [(x-qⱼ)·pⱼ] / (1 + ||x-qⱼ||²/σ²)²
        div_at_xi = 0;
        
        for k = 1:length(sigma_array)
            sigma_k = sigma_array(k);
            weight_k = weight_array(k);
            oosigma_k_sq = (1/sigma_k)^2;
            
            denominator_sq = (1 + sq_dists(i, :)' * oosigma_k_sq).^2;
            div_at_xi = div_at_xi + weight_k * (-2 * oosigma_k_sq) * sum(dot_prods ./ denominator_sq);
        end
        
        d_log_det_J_dt(i) = div_at_xi;
    end

    % 4. 将所有导数组合成一个列向量
    dY_dt = [pdot(:); qdot(:); d_log_det_J_dt];
end



% --- 嵌套函数: 分割状态向量 ---
function [p_vec, q_vec, log_det_J] = split_state_vector(Y, n, d)
    p_range = 1:(n*d);
    q_range = (n*d + 1):(2*n*d);
    log_det_J_range = (2*n*d + 1):(2*n*d + n);
    
    p_vec = Y(p_range, :);
    q_vec = Y(q_range, :);
    log_det_J = Y(log_det_J_range, :);
end