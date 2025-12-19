close all;
clear all;
clc;
datapath = '..\..\Gesture_Data\Gesture_Data\TEST222';
addpath(datapath)
dataname = 'TEST222_20251112_104758.json';


%% 信号检测算法参数设置
crEn= 1; % 0=不去直流，1=去直流

%% 路径设置
[path0, name0] = fileparts(dataname);
featherName = [datapath,'\feature_data\', name0,'_CrEn',num2str(crEn)]; % 输出文件名

%% === 读取RVAP文件并恢复变量 ===
featherName2 = [datapath,'\feature_data\', name0]; % 输出文件名
[path, name] = fileparts(featherName2);
if ~exist(path, 'dir')
mkdir(path);
end

file_rvap = [featherName2, '_rvap.csv'];

M = dlmread(file_rvap);     % 读入 5 × N 的矩阵
N = size(M, 2);

tarRs       = M(1, :);
tarVs       = M(2, :);
tarAs       = M(3, :);
tarPs       = M(4, :);
label_time  = M(5, :);

%% 调用函数提取有效块
NvldMin = 4;      % 至少4个有效值
NvldMax = 30;      % 最多20个有效值
NinvldMax = 2;    % 块内最多1个无效值（0或<平均值）
Ngap = 2;   % 最小块间隔

% [tarPs_flt, delay] = filter_lowdelay(tarPs, 10, 2.5, 'fir');
% 可视化结果: tarPs
 [blockCount, blockStart, blockEnd] = extractBlocksFromLabel(label_time, Ngap);
% extractAndVisualizeValidBlocks(tarPs, blockCount, blockStart, blockEnd);

%% 提取特征
featherNameWbox = [featherName,'_wbox_pos'];
plot_radar_data_wbox(tarRs, tarVs, tarAs, tarPs,featherNameWbox,blockCount, blockStart, blockEnd);

%% 提取衍生特征
feaInx = tarPs>0.1;
feaExtend_r = getfeas(tarRs,blockStart,blockEnd,feaInx);
feaExtend_v = getfeas(tarVs,blockStart,blockEnd,feaInx);
feaExtend_a = getfeas(tarAs,blockStart,blockEnd,feaInx);
feaExtend_p = getfeas(tarPs,blockStart,blockEnd,feaInx);
feaExtend = [feaExtend_r,feaExtend_v,feaExtend_a,feaExtend_p];
label = ones(size(feaExtend,1),1);
label(feaExtend(:,12)<0)=-1;

feadata = [tarRs;tarVs;tarAs;tarPs;label_time];
feaExtendLabel = [feaExtend,label];

% % % writematrix(feaExtendLabel, [featherName2,'.csv']);
dlmwrite([featherName2,'.csv'], feaExtendLabel, 'delimiter', ',');
% dlmwrite([[featherName2,'_rvap'],'.csv'], feadata, 'delimiter', ',');
%% 
function [blockCount, blockStart, blockEnd] = extractBlocksFromLabel(label_time, Ngap)
    % 根据 label_time 提取有效块
    % label_time: 0 = 无效；非0 = 某个有效块
    % Ngap: 相邻块的最小间隔（start2 - end1 >= Ngap）

    if nargin < 2
        Ngap = 1;
    end

    n = length(label_time);

    blockStart = [];
    blockEnd = [];

    % ---- 找 start ----
    for i = 1:n
        if label_time(i) ~= 0
            if i == 1 || label_time(i-1) == 0
                blockStart(end+1) = i;
            end
        end
    end

    % ---- 找 end ----
    for i = 1:n
        if label_time(i) ~= 0
            if i == n || label_time(i+1) == 0
                blockEnd(end+1) = i;
            end
        end
    end

    % ---- 块个数对齐 ----
    if length(blockStart) ~= length(blockEnd)
        error('blockStart 与 blockEnd 数量不一致！');
    end

    % ---- 按 Ngap 合并间隔过小的块 ----
    mergedStart = [];
    mergedEnd = [];

    if ~isempty(blockStart)
        curStart = blockStart(1);
        curEnd = blockEnd(1);

        for k = 2:length(blockStart)
            if blockStart(k) - curEnd < Ngap
                % 合并
                curEnd = blockEnd(k);
            else
                % 保存前一个块
                mergedStart(end+1) = curStart;
                mergedEnd(end+1) = curEnd;

                % 开始新的块
                curStart = blockStart(k);
                curEnd = blockEnd(k);
            end
        end

        % 最后一个块
        mergedStart(end+1) = curStart;
        mergedEnd(end+1) = curEnd;
    end

    blockStart = mergedStart;
    blockEnd = mergedEnd;
    blockCount = length(blockStart);
end


% 雷达数据可视化：4×1子图展示距离、速度、角度、能量随时间变化
function plot_radar_data_wbox(range_vec, speed_vec, angle_vec, power_vec,dataname,blockCount, blockStart, blockEnd)
% 输入参数检查
if length(range_vec) ~= length(speed_vec) || ...
        length(range_vec) ~= length(angle_vec) || ...
        length(range_vec) ~= length(power_vec)
    error('所有输入向量必须具有相同的长度');
end
% 生成时间索引（横轴）
time_idx = 1:length(range_vec);

% 创建4×1子图
figure('Name','雷达参数随时间变化','Position',[100 100 1000 800]);

% 第1个子图：距离（m）
subplot(4,1,1);
plot(time_idx, range_vec, 'b-', 'LineWidth',1.2);
grid on;
xlabel('时间索引');
ylabel('距离 (m)');
title('雷达目标距离随时间变化');
set(gca, 'FontName','SimHei', 'FontSize',10);  % 支持中文显示
plotMeanAndBlocks(range_vec, blockCount, blockStart, blockEnd);

% 第2个子图：速度（m/s）
subplot(4,1,2);
plot(time_idx, speed_vec, 'r-', 'LineWidth',1.2);
grid on;
xlabel('时间索引');
ylabel('速度 (m/s)');
title('雷达目标速度随时间变化');
set(gca, 'FontName','SimHei', 'FontSize',10);
plotMeanAndBlocks(speed_vec, blockCount, blockStart, blockEnd);

% 第3个子图：角度（°）
subplot(4,1,3);
plot(time_idx, angle_vec, 'g-', 'LineWidth',1.2);
grid on;
xlabel('时间索引');
ylabel('角度 (°)');
title('雷达目标角度随时间变化');
set(gca, 'FontName','SimHei', 'FontSize',10);
plotMeanAndBlocks(angle_vec, blockCount, blockStart, blockEnd);

% 第4个子图：能量（dB）
subplot(4,1,4);
plot(time_idx, power_vec, 'm-', 'LineWidth',1.2);
grid on;
xlabel('时间索引');
ylabel('能量 (dB)');
title('雷达目标能量随时间变化');
set(gca, 'FontName','SimHei', 'FontSize',10);
plotMeanAndBlocks(power_vec, blockCount, blockStart, blockEnd);
if dataname~=0
    [path, name] = fileparts(dataname);
    if ~exist(path, 'dir')
    mkdir(path);
    savefig(dataname);
    end
    
end
end

function avg = plotMeanAndBlocks(y, blockCount, blockStart, blockEnd)
    % 计算非负值的平均值并乘以0.1
    avg = mean(y(y >= 0)) * 0.1;
    
    % 打印序列非零值平均值（注：原代码实际计算的是非负值平均值，此处按原打印信息保留）
    % fprintf('序列非零值平均值：%.2f\n', avg);
    hold on
    % 绘制平均值参考线
    yline(avg, 'r--', '定位门限');
    
    % 标记有效块区域
    for k = 1:blockCount
        x = [blockStart(k), blockEnd(k), blockEnd(k), blockStart(k)];
        yFill = [min(y)-0.01, min(y)-0.01, max(y)+0.01, max(y)+0.01];
        fill(x, yFill, [0.8,0.8,1], 'EdgeColor', 'none', 'FaceAlpha', 0.3);
    end
end

%% [中位数, 标准差, 极差, 斜率]*n
function feaExtend = getfeas(oriData,blockStart,blockEnd,feaInx)
feaNum = length(blockStart);
feaExtend = zeros(feaNum,4);
for n = 1:feaNum
    oriDataCut = oriData(blockStart(n):blockEnd(n));
    feaInxCut = feaInx(blockStart(n):blockEnd(n));
    oriDataCutVld = oriDataCut(feaInxCut==1);
    feaExtend(n,:) = calcFeaExtend(oriDataCutVld);
end
end

function feas = calcFeaExtend(data)
% 计算中位数
median_val = median(data);

% 计算标准差（默认使用样本标准差，即除以n-1）
std_val = std(data);

% 计算极差（最大值减最小值）
range_val = max(data) - min(data);

% 计算斜率（(最大值-最小值)/索引差值，保留正负）
% 找到最大值和最小值的索引
[max_val, max_idx] = max(data);
[min_val, min_idx] = min(data);

% 计算索引差值（注意MATLAB索引从1开始）
idx_diff = max_idx - min_idx;

% 避免除以零（若最大值和最小值在同一位置）
if idx_diff == 0
    slope_val = 0;  % 或根据需要处理这种特殊情况
else
    slope_val = (max_val - min_val) / idx_diff;
end

% 将结果打包成向量输出 [中位数, 标准差, 极差, 斜率]

feas = [median_val, std_val, range_val, slope_val];

end
