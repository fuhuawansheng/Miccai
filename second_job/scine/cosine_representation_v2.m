% 加载数据
SL = get_streamlines('001_spd_tracts.Bfloat', [1.5 1.75 2.25]);
tract = SL{1000}';  % 提取第1000条轨迹并转置
figure; 
plot3(tract(1,:), tract(2,:), tract(3,:), '.b')  % 在三维空间中绘制轨迹


% 参数化
[arc_length, para] = parameterize_arclength(tract);

figure;
subplot(3,1,1); plot(para, tract(1,:));  % 绘制第1维度上的参数化
subplot(3,1,2); plot(para, tract(2,:));  % 绘制第2维度上的参数化
subplot(3,1,3); plot(para, tract(3,:));  % 绘制第3维度上的参数化

%WFS_tracts 函数使用傅里叶级数对轨迹进行余弦表示
% wfs 为重建后的轨迹，beta 是傅里叶系数。
[wfs, beta] = WFS_tracts(tract, para, 19);  % 计算余弦级数表示，19阶
% [wfs, beta] = WFS_tracts_2(tract, para, 19, 1);  % 计算余弦级数表示，19阶，舍弃前10阶
figure; 
plot3(tract(1,:), tract(2,:), tract(3,:), '.k')  % 绘制原始轨迹数据
hold on; 
plot3(wfs(:,1), wfs(:,2), wfs(:,3), '-b')  % 绘制重建后的轨迹数据

% wfs = WFS_resample(beta, 19, [0:0.01:1]);  % 仅使用101个点重采样
% hold on; plot3(wfs(:,1), wfs(:,2), wfs(:,3), '-r')  % 绘制重采样后的轨迹



% %-----------------------------------
% % Avearging the cosine representation
% % the matheamtical justifiation is given in [1]

% 向轨迹中添加噪声并模拟
tract2 = tract + normrnd(0,0.5,3,491);  % 在原轨迹上添加正态分布的噪声
hold on; 
plot3(tract2(1,:), tract2(2,:), tract2(3,:), '.y')  % 绘制添加噪声后的轨迹

[arc_length2, para2] = parameterize_arclength(tract2);
[wfs2, beta2] = WFS_tracts(tract2, para2, 19);  % 对添加噪声后的轨迹进行余弦级数表示
hold on; 
plot3(wfs2(:,1), wfs2(:,2), wfs2(:,3), '-k')  % 绘制重建后的轨迹


% % % avearge of tract + tract2

% 计算轨迹的平均表示
beta_a = (beta + beta2) / 2;  % 计算傅里叶系数的平均值
para_a = [1:200] / 200;  % 使用200个点的参数化结果
wfs_a = WFS_resample(beta_a, 19, para_a);  % 使用平均后的傅里叶系数重采样
figure; 
plot3(wfs_a(:,1), wfs_a(:,2), wfs_a(:,3), '-b')  % 绘制平均后的轨迹
hold on;
plot3(tract(1,:), tract(2,:), tract(3,:), '.k')  % 绘制原始轨迹
hold on;
plot3(wfs2(:,1), wfs2(:,2), wfs2(:,3), '-r')  % 绘制重建后的轨迹



% %------------------------------------
% % simulation example given in paper [1]
% % 模拟示例，源自文献[1]
% t = 0:0.1:10;  % 定义时间序列，从0到10，步长为0.1
% tract = [t.*sin(t); t.*cos(t); t];  % 创建模拟的3D轨迹，x = t*sin(t), y = t*cos(t), z = t

% figure; 
% plot3(tract(1,:), tract(2,:), tract(3,:), '.b');  % 使用3D散点图绘制模拟的轨迹，蓝色表示

% % 对轨迹进行弧长参数化
% [arc_length, para] = parameterize_arclength(tract);  % 计算轨迹的弧长参数化，返回弧长和参数化结果

% % 使用19阶余弦级数表示轨迹
% [wfs, beta] = WFS_tracts(tract, para, 19);  % 计算余弦级数表示，19阶傅里叶级数

% hold on; 
% plot3(wfs(:,1), wfs(:,2), wfs(:,3), 'r');  % 绘制重建后的轨迹，红色线表示重建结果



% %------------------------
% %stream tube visualization
% % 使用streamtube函数对轨迹进行可视化
% figure_streamtube(tract', 0.5, [1 .3 .3]);  % 使用streamtube函数对轨迹进行可视化
% camlight;  % 增加光照效果




% % %-------------------
% % % heat kernel smoothing

% % 加载EEG数据并使用加权余弦级数进行平滑
% load EEG.mat  % 加载EEG数据
% x = [1:3500] / 3500;  % 归一化时间序列
% k = 2000;  % 设置傅里叶级数的阶数
% sigma = 0.0001;  % 设置高斯核平滑参数

% % 对EEG数据进行加权傅里叶级数表示
% % WFS_COSINE 函数使用傅里叶级数对时间序列进行平滑，k 为傅里叶级数的阶数，sigma 为高斯核的平滑参数。
% [wfs, beta] = WFS_COSINE(EEG(1,:)', x', k, sigma);  % 对EEG数据进行平滑

% % 绘制原始EEG数据与平滑后的EEG数据
% figure; plot(EEG(1,:), '.k');  % 绘制原始EEG数据
% hold on; plot(wfs, 'r', 'linewidth', 1);  % 绘制平滑后的EEG数据





