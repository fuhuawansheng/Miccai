%%%%%%%%%%%%
% 计算余弦级数表示，舍弃前 m 阶余弦系数
%%%%%%%%%%%%

function [wfs, beta] = WFS_tracts_2(tract, para, k, m)

    % 计算参数个数
    n_vertex = length(para);
    para_even = [-para(n_vertex:-1:2) para];
    tract_even = [tract(:,n_vertex:-1:2) tract];

    % 构建余弦基函数矩阵 Y
    Y = zeros(2 * n_vertex - 1, k + 1);
    para_even = repmat(para_even', 1, k + 1);
    pi_factors = repmat([0:k], 2 * n_vertex - 1, 1) * pi;
    Y = cos(para_even .* pi_factors) * sqrt(2);

    % 计算 beta（余弦级数的系数）
    beta = pinv(Y' * Y) * Y' * tract_even';

    % 舍弃前 m 阶余弦系数
    beta(1:m, :) = 0;

    % 打印 beta
    % beta

    % 使用修改后的 beta 重建轨迹
    hat = Y * beta;

    % 提取中间部分作为最终的轨迹表示
    wfs = hat(n_vertex:(n_vertex * 2 - 1), :);

end
