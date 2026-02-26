function [coor_new,sz,Img_Dims,Vox_Dims]=get_trk(f_name)

%For file format specifications, refer to: http://www.trackvis.org/docs/?subsect=fileformat 
fprintf('Reading streamlines from file %s\n',f_name);

fid=fopen(f_name,'r');

%Number of paths
fseek(fid,988,'bof');
N=fread(fid,1,'*int32');
N=double(N);
if N>0
	fprintf('This file contains %d streamlines.\n',N); 
else
	fprintf('Number of streamlines contained in file was not written.\nDetermining manually.\n'); 
end

%Image dims
fseek(fid,6,'bof');
Img_Dims=fread(fid,3,'*int16');

%Voxel dims
fseek(fid,12,'bof');
Vox_Dims=fread(fid,3,'*float32');

%Number of properties stored for each streamline
% fseek(fid,238,'bof');
% P=fread(fid,1,'*int16');
% P=double(P);

fseek(fid,1000,'bof');
%Number of nodes per streamline
N=1000000;
sz=zeros(N,1);
coor=cell(N,1);
cnt=0; 
frst=0;
i=0;
tmp=1; 
while ~isempty(tmp)
    tmp=double(fread(fid,1,'*int32'));
    if ~isempty(tmp); 
        i=i+1;
        sz(i)=tmp;
        coor{i}=fread(fid,sz(i)*3,'*float32');
        %show_progress(i,N,frst);
        %frst=1;
    end
end
fclose(fid);

N=i;%length(sz); 
sz=sz([1:N]);

fprintf('This file contains %d streamlines.\n',N); 

%Map coor{i} from 1 by sz(i)*3 to sz(i) by 3
coor_new=cell(N,1);
for i=1:N 
    coor_new{i}=reshape(coor{i},3,sz(i))'; 
end
    


