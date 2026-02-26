%%%%%%%%%%%%%%%
% 说明：将.mat文件中的聚类数据写入CSV文件
% 该脚本加载之前保存的聚类数据（clusters.mat），并将其写入CSV文件（clusters.csv）。
% CSV文件包含三列：Cluster_ID、Streamline_Index 和 Label。


% 加载之前的聚类数据
load('/data/mzx/testline/cluster/clusters.mat');  % 加载 clusters_data 结构体

% 创建一个新的文件路径来保存CSV文件
csv_filename = '/data/mzx/testline/cluster/clusters.csv';
csv_file = fopen(csv_filename, 'w');

% 写入CSV的标题行
fprintf(csv_file, 'Cluster_ID,Streamline_Index,Label\n');
num_clusters = 5000;
% 遍历所有聚类类别，并将数据写入CSV文件
for cluster_idx = 1:num_clusters
    % 获取当前簇的流线索引和标签
    cluster_indices = clusters_data.(sprintf('Cluster_%d', cluster_idx)).indices;
    cluster_labels = clusters_data.(sprintf('Cluster_%d', cluster_idx)).labels;
    
    % 将流线索引和标签写入CSV文件
    for i = 1:length(cluster_indices)
        fprintf(csv_file, '%d,%d,%s\n', cluster_idx, cluster_indices(i), cluster_labels{i});
    end
end

% 关闭文件
fclose(csv_file);
disp('CSV file for clusters exported as clusters.csv');
