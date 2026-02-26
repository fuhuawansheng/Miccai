function write_trk_special(coor,f_name_trk,f_name_ref_trk,vox_dims,img_dims);

fid=fopen(f_name_trk,'w');
fid_ref=fopen(f_name_ref_trk,'r');

%Numbr of tracks 
N=length(coor);


%REPLICATE header
% id_string[6]	char	6 	ID string for track file. The first 5 characters must be "TRACK".
a=fread(fid_ref,6,'*char'); %%%6
fwrite(fid,a,'char');
% dim[3]	short int	6 	Dimension of the image volume.
a=fread(fid_ref,3,'*uint16'); %%%6
fwrite(fid,img_dims,'uint16');
% voxel_size[3]	float	12 	Voxel size of the image volume.
a=fread(fid_ref,3,'float32');
fwrite(fid,vox_dims,'float32');
% origin[3]	float	12 	Origin of the image volume. This field is not yet being used by TrackVis. That means the origin is always (0, 0, 0).
a=fread(fid_ref,3,'float32');
fwrite(fid,a,'float32');
% n_scalars	short int	2 	Number of scalars saved at each track point (besides x, y and z coordinates).
a=fread(fid_ref,1,'*uint16');
fwrite(fid,a,'uint16');
% scalar_name[10][20]	char	200 	Name of each scalar. Can not be longer than 20 characters each. Can only store up to 10 names.
a=fread(fid_ref,200,'*char');
fwrite(fid,a,'char');
% n_properties	short int	2 	Number of properties saved at each track.
a=fread(fid_ref,1,'*uint16');
fwrite(fid,a,'uint16');
% property_name[10][20]	char	200 	Name of each property. Can not be longer than 20 characters each. Can only store up to 10 names.
a=fread(fid_ref,200,'*char');
fwrite(fid,a,'char');
%%%%%%%%%%%%%%%%%%%
%NEW VERSION
%vox_to_ras[4][4]	float	64
a=fread(fid_ref,16,'float32');
a;
fwrite(fid,a,'float32');
% reserved[444]	char	444 	Reserved space for future version.
a=fread(fid_ref,444,'*char');
fwrite(fid,a,'char');
%%%%%%%%%%%%%%%%%%%
% voxel_order[4]	char	4 	Storing order of the original image data. Explained here.
a=fread(fid_ref,4,'*char');
%a=['R','P','S',' ']'
fwrite(fid,a,'char');
% pad2[4]	char	4 	Paddings.
a=fread(fid_ref,4,'*char');
fwrite(fid,a,'char');
% image_orientation_patient[6]	float	24 	Image orientation of the original image. As defined in the DICOM header.
ftell(fid_ref);
a=fread(fid_ref,6,'float32');
%a=[-1 0 0 0 1 0]'
fwrite(fid,a,'float32');
% pad1[2]	char	2 	Paddings.
a=fread(fid_ref,2,'*char');
fwrite(fid,a,'char');
% invert_x	unsigned char	1 	Inversion/rotation flags used to generate this track file. For internal use only.
% invert_y	unsigned char	1 	As above.
% invert_x	unsigned char	1 	As above.
% swap_xy	unsigned char	1 	As above.
% swap_yz	unsigned char	1 	As above.
% swap_zx	unsigned char	1 	As above.
a=fread(fid_ref,6,'*char');
fwrite(fid,a,'char');
% n_count	int	4 	Number of tracks stored in this track file. 0 means the number was NOT stored.
a=fread(fid_ref,1,'*int32');
fseek(fid,988,'bof');
ftell(fid);
fwrite(fid,N,'int32');
% version	int	4 	Version number. Current version is 1.
a=fread(fid_ref,1,'*int32');
fwrite(fid,a,'int32');
% hdr_size	int	4 	Size of the header. Used to determine byte swap. Should be 1000.
a=fread(fid_ref,1,'*int32');
fwrite(fid,a,'int32');

fseek(fid,1000,'bof');

for i=1:length(coor)
    tmp=coor{i}';
    tmp=tmp(:);
    fwrite(fid,length(tmp)/3,'int32'); 
    fwrite(fid,tmp,'float32'); 
end
fclose(fid);
fclose(fid_ref); 
