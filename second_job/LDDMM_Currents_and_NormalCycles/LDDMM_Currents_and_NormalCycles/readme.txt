
This codes is for performing landmark/measure/currents/normal cycles matching in the Large Deformation Diffeomorphic Metric Mapping framework (LDDMM)

Demo programs are located in this folder :
demo_gui : graphical interactive demo (for landmark and measure matching examples only)
demo_curves_Normal_Cycles : example of matching using normal cycle metrics on curves
demo_surf_currents : example of matching using currents metrics on surfaces and Gpu implementatio for convolutions

 Notes :
 * Regarding speed, there are three possibilities for computing the kernel convolutions. This can be changed in the body of function MatchLandmarks (lines 12 to 14) : 
 - Matlab direct implementation, which is the default. This can be slower depending on the version of Matlab and/or the operating system. Typically it can be very slow on Matlab running on Linux.
 - Implementation through mex files. Mex files are stored in the MexKernels folder. When using this mode, if no correct files are found in the folder, the Matlab program will try to recompile the mex files before running.
- Implementation through Mex files that use Cuda. This is useful only for large number of points (between 10^2 and 10^5). This requires a Nvidia Gpu card with Cuda installation.
* I have included also a small demo program "script_meas" for performing unlabelled points matching using measures. Please email me if you would like to use it and want more information.

For any questions please email me :
joan.glaunes@gmail.com
 
这段代码是用于在大变形可微分度量映射框架（LDDMM）中执行地标/测量/电流/正常循环匹配的。

演示程序位于以下文件夹中：

demo_gui：图形交互式演示（仅用于地标和测量匹配示例）
demo_curves_Normal_Cycles：使用正常循环度量在曲线上进行匹配的示例
demo_surf_currents：使用电流度量在表面上进行匹配的示例，以及用于卷积的GPU实现
注意事项：

关于速度，有三种计算核卷积的可能性。这可以在函数 MatchLandmarks 的主体中更改（第12到14行）：

Matlab直接实现，这是默认选项。根据Matlab版本和/或操作系统的不同，这可能会较慢。通常在运行Linux的Matlab上可能会非常慢。
通过mex文件实现。Mex文件存储在 MexKernels 文件夹中。当使用这种模式时，如果在文件夹中找不到正确的文件，Matlab程序将在运行前尝试重新编译mex文件。
通过使用Cuda的Mex文件实现。这仅对大量点（在10^2到10^5之间）有用。这需要安装了Cuda的Nvidia GPU卡。
我还包括了一个小型演示程序 "script_meas"，用于使用测量进行未标记点匹配。如果您想使用它并需要更多信息，请发送电子邮件给我。

如有任何问题，请发送电子邮件至：joan.glaunes@gmail.com