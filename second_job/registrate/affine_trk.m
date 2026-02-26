function affine_trk(affine_mat,targ,f_name_trk,f_name_mni_trk)


[hdr,data]=read(targ);
img_dims_targ=size(data);
vox_dims_targ=[hdr.dim.pixdim(2),hdr.dim.pixdim(3),hdr.dim.pixdim(4)]; 


[coor,sz,~,Vox_Dims]=get_trk(f_name_trk);
% Img_Dims=double(Img_Dims);
Vox_Dims=double(Vox_Dims);


%Read rotation matrix
% a=cell2mat(struct2cell(load(affine_mat))); % a=dlmread(affine_mat); %revised by qjl 2024-6-7
if strcmp(affine_mat(end-2:end), 'txt')
    fid = fopen(affine_mat,'r');
    p_line='';
    while ~feof(fid)
        tmp_line=fgetl(fid);
        if startsWith(strtrim(tmp_line),'Parameters:')
            p_line=strtrim(tmp_line);
            break;
        end
    end
    fclose(fid);

    vals=str2num(strrep(p_line,'Parameters:',''));
    a=eye(4);
    a(1:3,1:3)=reshape(vals(1:9),3,3);
    a(1:3,4)=vals(10:12)';

else
    a=load(affine_mat,'-ASCII'); % a=dlmread(affine_mat); %revised by qjl 2024-6-7
    a=a([1:4],[1:4]); 
    
end

disp('The affine matrix is:');
disp(a);

fprintf('Registering streamlines\n');
% frst=0; % by qjl 20240607
cnt=0;
coor_new=cell(length(find(sz>0)),1);
for i=1:length(sz)
    if sz(i)>0
    
        %Go to voxel coordinates
        int_coor=coor{i}./repmat(Vox_Dims',sz(i),1);

        % %Swap the x-coor (FSL specific)
        % int_coor(:,1)=(Img_Dims(1))-int_coor(:,1); 
    
        %Go to mm coordinates
        int_coor=int_coor.*repmat(Vox_Dims',sz(i),1);

        %Affine
        tmp=a*[int_coor(:,1)';int_coor(:,2)';int_coor(:,3)';ones(1,size(int_coor,1))]; 
        int_coor(:,1)=tmp(1,:)';
        int_coor(:,2)=tmp(2,:)';
        int_coor(:,3)=tmp(3,:)';
    
        %Re-swap the x-coor (FSL specific)
        int_coor=int_coor./repmat(vox_dims_targ,sz(i),1);
        % int_coor(:,1)=(img_dims_targ(1))-int_coor(:,1); 
        int_coor=int_coor.*repmat(vox_dims_targ,sz(i),1);

        %Store 
        cnt=cnt+1;
        coor_new{cnt}=int_coor;
    
        %show_progress(i,length(sz),frst);  % by qjl 20240607
        %frst=1;  % by qjl 20240607
    end
end

fprintf('%d streamlines in original file. %d streamlines written\n',length(sz),cnt);
 
f_name_ref_trk=f_name_trk; 
write_trk_special(coor_new,f_name_mni_trk,f_name_ref_trk,vox_dims_targ,img_dims_targ);
