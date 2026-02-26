function [con_mat_dis,con_mat,node_order]=get_con_mat(Trk_File,Node_Template,Length_Thresh,Output_Trk_Stub)

%Read in node template 
[hdr,data]=read(Node_Template);
node_order=setdiff(unique(data),0);
cross_ind=zeros(max(node_order),1); 
cross_ind(node_order)=[1:length(node_order)]; 

%Number of nodes
N=length(node_order);
fprintf('%d nodes identified\n',N); 

%Read in trk file 
[coor,sz,Img_Dims,Vox_Dims]=get_trk(Trk_File); 
Img_Dims=double(Img_Dims);
Vox_Dims=double(Vox_Dims); 

%Type of each streamline 
%status=[1,0,0,0] streamline between two distinct nodes
%status=[0,1,0,0] streamline between same node (self-loop)
%status=[0,0,1,0] streamline satisfies length threshold
%status=[0,0,0,1] streamline with at least one end not within a node
status=zeros(length(sz),4);

%Initialize connectivity matrix
con_mat=zeros(N,N);
con_mat_dis=zeros(N,N);

% frst=0;   % revised by QJL 20240607
for i=1:length(sz)
    %Streamline length
    strm_len=sum(sqrt(sum(diff(coor{i}).^2,2)));
    
    tp=coor{i}./repmat(Vox_Dims',sz(i),1);
    tp=tp+1;
    tp=floor(tp);
         
    % u=sub2ind(Img_Dims',tp(1,1),tp(1,2),tp(1,3)); 
    % v=sub2ind(Img_Dims',tp(sz(i),1),tp(sz(i),2),tp(sz(i),3)); 
    
    u=data(tp(1,1),tp(1,2),tp(1,3));
    v=data(tp(sz(i),1),tp(sz(i),2),tp(sz(i),3));   % u and v are equal to zeros. 
    if ~u
        continue;  % revised by qjl 20240607 % for black holes in the atlas
        % u=cross_ind(u);  % revised by qjl 20240607 % for black holes in the atlas
    end
    if ~v
        continue;  % revised by qjl 20240607 % for black holes in the atlas
        % v=cross_ind(v);  % revised by qjl 20240607 % for black holes in the atlas
    end
    
    %Determine status
    if ~u || ~v
        %streamline with at least one end not within a node
        status(i,4)=1;
    elseif u==v
        %streamline between same node (self-loop)
        status(i,2)=1; 
    else
        %streamline between two distinct nodes
        status(i,1)=1;
    end
    if strm_len>Length_Thresh
        %streamline satisfies length threshold
        status(i,3)=1; 
    end
    
    %Populate connectivity matrix
    if (status(i,1) || status(i,2)) && status(i,3)
        con_mat(u,v)=con_mat(u,v)+1;
        con_mat(v,u)=con_mat(v,u)+1; 

        con_mat_dis(u,v)=con_mat_dis(u,v)+strm_len;
        con_mat_dis(v,u)=con_mat_dis(v,u)+strm_len;
    end 
    % show_progress(i,length(sz),frst);%没有此函数，这个只是显示过程   % revised by QJL 20240607
    % frst=1;   % revised by QJL 20240607
end
con_mat_dis=con_mat_dis./con_mat;
con_mat_dis(isnan(con_mat_dis))=0;
con_mat(logical(eye(size(con_mat))))=0;
con_mat_dis(logical(eye(size(con_mat_dis))))=0;

%Report overall status
fprintf('Total of %d streamlines considered\n',length(sz)); 
fprintf('%d were used to populate connectivity matrix\n',sum((status(:,1)|status(:,2))&status(:,3))); 
fprintf('Omitted %d with at least one end not within a node\n',sum(status(:,4))); 
fprintf('Omitted %d not satsfying length threshold\n',sum(~status(:,3)));
fprintf('%d self loops\n', sum(status(:,2)));

%Write outputs
% the below codes can do not to run in the batch processing!
%这个大概是写出有多少fibers被使用了
if ~isempty(Output_Trk_Stub)
    ind_keep=find((status(:,1)|status(:,2))&status(:,3));
    ind_del=find(status(:,4)|~status(:,3)); 
    coor_keep=cell(length(ind_keep),1);
    for i=1:length(ind_keep)
        coor_keep{i}=coor{ind_keep(i)}; 
    end
    write_trk_special(coor_keep,'Output_keep_trk.trk',Trk_File,Img_Dims,Vox_Dims); %
    clear coor_keep
    coor_del=cell(length(ind_del),1);
    for i=1:length(ind_del)
        coor_del{i}=coor{ind_del(i)}; 
    end
    write_trk_special(coor_del,'Output_del_trk.trk',Trk_File,Img_Dims,Vox_Dims); %
    clear coor_del
end
    
        

    
    
        
        

