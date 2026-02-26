function resample_trk(input_trk, output_trk, new_voxel_size)
    % 读取trk文件
    [coor, sz, Img_Dims, Vox_Dims] = get_trk(input_trk);
    
    % 初始化新的坐标数组
    coor_new = cell(length(find(sz>0)), 1);
    cnt = 0;
    
    % 处理每个纤维束
    for i = 1:length(sz)
        if sz(i) > 0
            % 转换到体素空间
            int_coor = coor{i}./repmat(Vox_Dims', sz(i), 1);
            
            % 在体素空间进行缩放
            scale_factor = new_voxel_size / Vox_Dims(1);
            int_coor = int_coor * scale_factor;
            
            % 转回物理空间，使用新的体素大小
            int_coor = int_coor * new_voxel_size;
            
            % 存储结果
            cnt = cnt + 1;
            coor_new{cnt} = int_coor;
        end
    end

    
    % 写入新的trk文件
    write_trk_special(coor_new, output_trk, input_trk, ...
                     [new_voxel_size, new_voxel_size, new_voxel_size], ...
                     Img_Dims);
end