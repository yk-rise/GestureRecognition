import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import pandas as pd
from scipy import stats
import numpy as np
import itertools
from scipy.signal import convolve2d, convolve
import matplotlib.colors as mcolors
import time
import cv2
import matplotlib.colors as mcolors

#-----------------------------配置条项-----------------------------
# 输入数据为时域信号--暂时先不设置这个，一直处理时域信号
INPUT_DATA_TYPE = 0 # 0: 时域信号，1: 频域信号
labeling_in_progress = False
# 画图前要使能对应的功能
DRAW_MODE = 5  # 0: 绘制时域, 1:1DFFT信号，2: 绘制RDM, 3: 绘制CFAR图, 4: 绘制方位图(暂不可用), 5: 绘制特征图（折线）， 6: 绘制特征图（散点图）
TEST_MODE = 0  # (测试时DRAW_MODE不可5、6，测试代码需在DRAW_MODE之后运行): 不测试，1: 测试底噪、信噪比，2: 测试相关性和相位差
# if INPUT_DATA_TYPE == 0:
#----------------------------------------------------#
# 使能时域CHIRP累积平均
USE_CHIRP_AVERAGING = False
# 使能频域CHIRP累积平均
USE_CHIRP_FREQUENCY_AVERAGING = False  
#----------------------------------------------------#

# 使能1dfft
USE_CHIRP_1DFFT = True
# 使能2DFFT
USE_CHIRP_2DFFT = True
# 使能CFAR
USE_CFAR = True
# 使能手势特征
USE_GESTURE_FEATURE = True
# 使能手势识别
USE_GESTURE_RECOGNITION = False
# 使能线性回归
USE_LINEAR_REGRESSION = False
#----------------------------------------------------#
# 滤波器配置
# 时域滑动平均
USE_SLIDING_AVERAGE = False

#----------------------------------------------------#
#----------------------------------------------------#
#----------------------------------------------------#
# 时域接收配置
NUM_RANGE_BIN = 10 # 实际关注range单元数

NUM_CHIRPS = 64 # 时域信号模式下的CHIRP数
NUM_POINTS = 128  # 时域信号模式下的频点数
FRAMES_TO_COLLECT = 100  # 目标采集帧数
paused = False  # 初始状态为不暂停
current_frame_count = 0  # 当前已处理的帧数
PROCESS_FRAME_RATE = 100 if DRAW_MODE != 5 and DRAW_MODE != 6 and TEST_MODE == 0 else 1  # 处理帧率,默认100，在处理特征时为1，因为特征图是最后统一画图
BYTES_PER_POINT = 1  # 每个频点的字节数
NUM_ANTS = 2  # 天线数
freq = 23.2e9  # 23.2GHz
c = 3e8  # 光速
LAMBDA = c / freq
BANDWIDTH = 1.5e9  # 1.5GHz
# BANDWIDTH = 1.6e9 * 512 / 1280  # 1.6GHz
CHIRP_TIME = 0.000446  # 446us
RANGE_RES = c / (2 * BANDWIDTH)
VEC_RES = LAMBDA / (2 * NUM_CHIRPS * CHIRP_TIME)


#----------------------------------------------------#
# 时域累积配置
# 累积chirp数
CHIRP_SUM_NUM = 4
#----------------------------------------------------#
# 1DFFT配置
CHIRP_1DFFT_POINT_NUM = 128  # 512个频点
CHIRP_1DFFT_AMPLITUDE = 1500  # 1DFFT幅度范围
BACK_NOISE_FACTOR = 6  # 背景噪声系数
#----------------------------------------------------#
# 2DFFT配置
CHIRP_2DFFT_POINT_NUM = 64  # 2DFFT点数、帧数
CHIRP_2DFFT_AMPLITUDE = 1000  # 2DFFT幅值范围
#----------------------------------------------------#
# CFAR配置
NumTrain = (1, 3)
NumGuard = (1, 2)
Threshold = 2
# 手势识别配置
MAX_RANGE = 1  # 最大检测距离
MAX_VEL = 1  # 最大检测速度
MIN_VEL = -1  # 最小检测速度

VALID_NUM = 5 #有效个数
WINDOW_SIZE = 20 #窗长

# 原始特征数
ORI_FEATURE_NUM = 4

#---------------------------画图函数配置-----------------
# update函数配置

# 当前帧缓冲区
current_ant1 = np.zeros((256, NUM_POINTS), dtype=np.int8)
current_ant2 = np.zeros((256, NUM_POINTS), dtype=np.int8)
x_index = np.arange(NUM_POINTS)
# 背景噪声更新
ant1_back_noise_pre = np.full((NUM_CHIRPS, CHIRP_1DFFT_POINT_NUM//2), 2000)
ant2_back_noise_pre = np.full((NUM_CHIRPS, CHIRP_1DFFT_POINT_NUM//2), 2000)
#---------------------------------------------------------------
# JSON文件读取配置
JSON_FILE_PATH = '../Gesture_Data/Gesture_Data/1DFFT_TEST10/1DFFT_TEST10_20251110_154118.json'  # JSON文件路径
TIME_FILE_PATH = '../Gesture_Data/Gesture_Data/test1_video/test1_video_20251108_182552_video_timestamps.json'  # 时间戳文件路径
VIDEO_FILE_PATH = '../Gesture_Data/Gesture_Data/test1_video/test1_video_20251108_182552.mp4'  # 视频文件路径
frame_data_list = []  # 存储所有帧数据
current_frame_index = 0  # 当前处理的帧索引

def load_json_data():
    """加载JSON数据文件"""
    global frame_data_list
    try:
        with open(JSON_FILE_PATH, 'r') as f:
            data = json.load(f)
            frame_data_list = data  # 假设JSON文件直接包含帧数据列表
        print(f"成功加载JSON数据，共 {len(frame_data_list)} 帧")
    except Exception as e:
        print(f"加载JSON文件失败: {e}")
        frame_data_list = []
def on_key(event):
    global paused, current_frame_index
    if event.key == 'r':  # 空格键重置
        current_frame_index = 0
    elif event.key == 'q':  # q键退出
        plt.close('all')
    elif event.key == ' ':  # 空格键用于暂停/继续
        paused = not paused
        print("暂停" if paused else "继续")

    elif event.key == 'left':  # 左箭头键用于前一帧
        if not paused:
            paused = True
            print("已暂停")
        if current_frame_index > 0:
            current_frame_index -= 2
            
            paused = False
            update_display(current_frame_index)
            paused = True
            print(f"当前帧: {current_frame_index}/{FRAMES_TO_COLLECT}")

        else:
            print("已经是第一帧")

    elif event.key == 'right':  # 右箭头键用于后一帧
        if not paused:
            paused = True
            print("已暂停")
        if current_frame_index < FRAMES_TO_COLLECT - 1:
            # current_frame_index += 1
            
            paused = False
            update_display(current_frame_index)
            paused = True
            print(f"当前帧: {current_frame_index}/{FRAMES_TO_COLLECT}")
        else:
            print("已经是最后一帧")
#---------------------------------------------------------------
def update_display(frame):
    # 调用更新函数
    artists = update(frame)
    # 重绘画布
    fig.canvas.draw_idle()

def get_valid_filename():
    """获取有效的文件名"""
    data_dir = '../Gesture_Data/Test_Data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    while True:
        filename = input("请输入要保存的文件名（命名规则：测试数据类型_测试环境（无人、单人、多人））：")
        full_path = os.path.join(data_dir, filename + '.json')
        # 确保目录存在
        dirname = os.path.dirname(full_path)
        if dirname and not os.path.exists(dirname):
            try:
                os.makedirs(dirname)
            except Exception as e:
                print(f"创建目录失败：{e}")
                continue
        # 检查文件扩展名
        if not full_path.endswith('.json'):
            full_path += '.json'
        # 检查文件是否已存在
        if os.path.exists(full_path):
            overwrite = input(f"文件 {full_path} 已存在，是否覆盖？(y/n): ")
            if overwrite.lower() != 'y':
                continue
        return full_path
    


def save_derivative_features_to_csv(derivative_features, output_dir):
    """
    将字典中的每个特征保存为单独的CSV文件

    """
    try:
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 保存每个特征
        for feature_name, feature_data in derivative_features.items():
            # 创建文件名
            filename = os.path.join(output_dir, f"{feature_name}.csv")
            
            # 将二维数组转换为DataFrame并保存
            df = pd.DataFrame(feature_data)
            df.to_csv(filename, index=False, header=False)
            print(f"已保存 {feature_name} 到 {filename}")
        
        return True
    except Exception as e:
        print(f"保存文件时出错: {e}")
        return False

def get_valid_filename_4csv():
    """获取有效的文件名"""
    data_dir = '../Gesture_Data/Feature_Data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    while True:
        filename = input("请输入要保存的文件夹：")
        full_path = os.path.join(data_dir, filename )
        # 确保目录存在
        dirname = os.path.dirname(full_path)
        if dirname and not os.path.exists(dirname):
            try:
                os.makedirs(dirname)
            except Exception as e:
                print(f"创建目录失败：{e}")
                continue

        return full_path# 绘图设置
# 全局设置
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
if DRAW_MODE == 0:
# 初始化图表
    # plt.ion()
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    line1, = ax1.plot([], [], lw=2, color='blue')
    line2, = ax2.plot([], [], lw=2, color='red')
    ax1.set_title('ANT 1')
    ax1.set_xlim(0, NUM_POINTS-1)
    ax1.set_ylim(-128, 128)  # 初始Y轴范围
    ax1.set_xlabel('Sample Index')  # 添加X轴标签
    ax1.set_ylabel('Amplitude')     # 添加Y轴标签

    ax2.set_title('ANT 2')
    ax2.set_xlim(0, NUM_POINTS-1)
    ax2.set_ylim(-128, 128)  # 初始Y轴范围
    ax2.set_xlabel('Sample Index')  # 添加X轴标签
    ax2.set_ylabel('Amplitude')     # 添加Y轴标签

    ax1.grid(True)
    ax2.grid(True)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax2.tick_params(axis='both', which='major', labelsize=10)
    plt.subplots_adjust(hspace=0.5, top=0.95, bottom=0.1, left=0.1, right=0.95)
    # fig.canvas.draw()
    # plt.show(block=False)
    # print(f"使用Chirp模式，频点数: {NUM_POINTS}, 每点字节数: {BYTES_PER_POINT}")
if DRAW_MODE == 1:
    # 初始化图表
    # plt.ion()
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    # 生成固定的坐标网格
    x = np.arange(NUM_CHIRPS)
    y = np.arange(NUM_RANGE_BIN)
    X, Y = np.meshgrid(x, y)
    ant1_data = np.zeros((NUM_RANGE_BIN, NUM_CHIRPS))
    ant2_data = np.zeros((NUM_RANGE_BIN, NUM_CHIRPS))
    mesh1 = ax1.pcolormesh(X, Y, ant1_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_1DFFT_AMPLITUDE)
    mesh2 = ax2.pcolormesh(X, Y, ant2_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_1DFFT_AMPLITUDE)
    fig.colorbar(mesh1, ax=ax1)
    fig.colorbar(mesh2, ax=ax2)
    ax1.set_title('ANT 1')
    ax1.set_xlabel('Chirp Index')  # 添加X轴标签
    ax1.set_ylabel('Range Bin')     # 添加Y轴标签
    ax2.set_title('ANT 2')
    ax2.set_xlabel('Chirp Index')  # 添加X轴标签
    ax2.set_ylabel('Range Bin')     # 添加Y轴标签

    plt.subplots_adjust(hspace=0.5, top=0.95, bottom=0.1, left=0.1, right=0.95)
    # plt.show(block=False)
if DRAW_MODE == 2:
    x = np.arange(NUM_POINTS//2)
    y = np.arange(NUM_CHIRPS) - (NUM_CHIRPS // 2)
    X, Y = np.meshgrid(x, y)
    ant1_data = np.zeros((NUM_CHIRPS, NUM_POINTS//2))
    ant2_data = np.zeros((NUM_CHIRPS, NUM_POINTS//2))
    mesh1 = ax1.pcolormesh(X, Y, ant1_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_2DFFT_AMPLITUDE)
    mesh2 = ax2.pcolormesh(X, Y, ant2_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_2DFFT_AMPLITUDE)
    fig.colorbar(mesh1, ax=ax1)
    fig.colorbar(mesh2, ax=ax2)
    ax1.set_title('ANT 1')
    ax1.set_xlabel('Range Index')  # 添加X轴标签
    ax1.set_ylabel('Doppler Index')     # 添加Y轴标签
    ax2.set_title('ANT 2')
    ax2.set_xlabel('Range Index')  # 添加X轴标签
    ax2.set_ylabel('Doppler Index')     # 添加Y轴标签
if DRAW_MODE == 3:
    x = np.arange(NUM_POINTS//2)
    y = np.arange(NUM_CHIRPS) - (NUM_CHIRPS // 2)
    X, Y = np.meshgrid(x, y)
    ant1_data = np.zeros((NUM_CHIRPS, NUM_POINTS//2))
    ant2_data = np.zeros((NUM_CHIRPS, NUM_POINTS//2))
    mesh1 = ax1.pcolormesh(X, Y, ant1_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_2DFFT_AMPLITUDE)
    mesh2 = ax2.pcolormesh(X, Y, ant2_data, shading='auto', cmap='plasma', vmin=0, vmax=CHIRP_2DFFT_AMPLITUDE)
    fig.colorbar(mesh1, ax=ax1)
    fig.colorbar(mesh2, ax=ax2)
    ax1.set_title('ANT 1')
    ax1.set_xlabel('Range Index')  # 添加X轴标签
    ax1.set_ylabel('Doppler Index')     # 添加Y轴标签
    ax2.set_title('ANT 2')
    ax2.set_xlabel('Range Index')  # 添加X轴标签
    ax2.set_ylabel('Doppler Index')     # 添加Y轴标签
if DRAW_MODE == 4:
    fig, ax = plt.subplots()
    ax.set_xlim(0, 5)
    ax.set_ylim(-2, 2)
    N = 10
    x = np.zeros(N)  # 初始全 0
    y = np.zeros(N)

    ax.set_title('Target Pointcloud')
    ax.set_xlabel('Y Range (m)')
    ax.set_ylabel('X Range (m)')
    scatter = ax.scatter(x, y, c='blue', s=30)
if DRAW_MODE == 5:
    # 初始化图表
    figures = []
    axes = []
    lines = []
    plot_configs = [
        {'title': 'RANGE', 'vmin': 0, 'vmax': 1},
        {'title': 'VELOCITY', 'vmin': -1, 'vmax': 1},
        {'title': 'THETA', 'vmin': -90, 'vmax': 90},
        # {'title': 'SNR', 'vmin': 0, 'vmax': 10000},
        # {'title': 'X', 'vmin': 0, 'vmax': 1},
        # {'title': 'Y', 'vmin': -1, 'vmax': 1},
        # {'title': 'VX', 'vmin': -1, 'vmax': 1},
        # {'title': 'VY', 'vmin': -1, 'vmax': 1},
        # {'title': 'Weighted Doppler', 'vmin': -1, 'vmax': 1},
        {'title': 'Instant Energy', 'vmin': 0, 'vmax': 30000}
        # {'title': 'Weighted Range', 'vmin': 0, 'vmax': 1}
    ]
    # 创建存储100帧数据的数组
    frame_data = {
        'range': np.zeros(FRAMES_TO_COLLECT),
        'velocity': np.zeros(FRAMES_TO_COLLECT),
        'theta': np.zeros(FRAMES_TO_COLLECT),
        # 'snr': np.zeros(FRAMES_TO_COLLECT),
        # 'x': np.zeros(FRAMES_TO_COLLECT),
        # 'y': np.zeros(FRAMES_TO_COLLECT),
        # 'vx': np.zeros(FRAMES_TO_COLLECT),
        # 'vy': np.zeros(FRAMES_TO_COLLECT),
        # 'weighted_doppler': np.zeros(FRAMES_TO_COLLECT),
        'instant_energy': np.zeros(FRAMES_TO_COLLECT)
        # 'weighted_range': np.zeros(FRAMES_TO_COLLECT)
    }

    derivative_features = {
        'bounding_box': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),

        'slope': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'convexity': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'curvature': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'length': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'mean_deviation': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'zero_crossing': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'range': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'std': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'variance': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'median': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'mean': np.zeros((ORI_FEATURE_NUM,FRAMES_TO_COLLECT - WINDOW_SIZE + 1)),
        'labels':np.zeros(FRAMES_TO_COLLECT - WINDOW_SIZE + 1)

    }

    data_list = [np.zeros(FRAMES_TO_COLLECT) for _ in range(ORI_FEATURE_NUM)]

if DRAW_MODE == 6:
    # 初始化图表
    # 提高处理速率
    PROCESS_FRAME_RATE = 1
    figures = []
    axes = []
    scatters = []
    plot_configs = [
        {'title': 'RANGE', 'ylim': (0, 1)},
        {'title': 'VELOCITY', 'ylim': (-7, 7)},
        {'title': 'THETA', 'ylim': (-np.pi, np.pi)},
        {'title': 'SNR', 'ylim': (0, 10000)},
        {'title': 'X', 'ylim': (0, 1)},
        {'title': 'Y', 'ylim': (-1, 1)},
        {'title': 'VX', 'ylim': (-7, 7)},
        {'title': 'VY', 'ylim': (-7, 7)}
    ]
    # 创建存储100帧数据的数组
    frame_data = {
        'range': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'velocity': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'theta': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'snr': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'x': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'y': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'vx': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])},
        'vy': {'x_coords': np.array([]), 'values': np.array([]), 'amplitudes': np.array([])}
    }
if TEST_MODE == 1:
    test1_data = {
        'mean_noise_level_ant1': np.array([]),
        'mean_noise_level_ant2': np.array([]),
        'snr_ant1': np.array([]),
        'snr_ant2': np.array([])
    }
if TEST_MODE == 2:
    test2_data = {
        'correlation': np.array([]),
        'theta': np.array([]),
        'theta_ant1': np.array([]),
        'theta_ant2': np.array([]),
        'range_ant1': np.array([]),
        'range_ant2': np.array([])
    }
# 2. 初始化函数
def init():
    if DRAW_MODE == 0:
        line1.set_data([], [])
        line2.set_data([], [])
        print(f"success init")
        return line1, line2
    elif DRAW_MODE == 1:
        # 初始化两个mesh的数据为0
        mesh1.set_array(np.zeros(NUM_RANGE_BIN * NUM_CHIRPS))
        mesh2.set_array(np.zeros(NUM_RANGE_BIN * NUM_CHIRPS))
        return mesh1, mesh2
    elif DRAW_MODE == 2:
        mesh1.set_array(np.zeros(NUM_CHIRPS * NUM_POINTS //2))
        mesh2.set_array(np.zeros(NUM_CHIRPS * NUM_POINTS //2))
        return mesh1, mesh2
    elif DRAW_MODE == 3:
        mesh1.set_array(np.zeros(NUM_CHIRPS * NUM_POINTS //2))
        mesh2.set_array(np.zeros(NUM_CHIRPS * NUM_POINTS //2))
        return mesh1, mesh2
    elif DRAW_MODE == 4:
        scatter.set_offsets(np.empty((0, 2)))  # 空二维数组
        return scatter,
    elif DRAW_MODE == 5:
        print(f"back init")
        # for i in range(11):
        #     fig = plt.figure(figsize=(10, 6))
        #     figures.append(fig)
        #     ax = fig.add_subplot(111)
        #     axes.append(ax)
            
        #     # 创建初始线条
        #     line, = ax.plot([], [], 'b-')
        #     lines.append(line)
            
        #     # 设置标题和标签
        #     ax.set_title(f'Feature {i+1}: {plot_configs[i]["title"]}')
        #     ax.set_xlabel('Frame')
        #     ax.set_ylabel(plot_configs[i]["title"])
            
        #     # 设置坐标轴范围
        #     ax.set_xlim(0, FRAMES_TO_COLLECT)
        #     ax.set_ylim(plot_configs[i]['vmin'], plot_configs[i]['vmax'])
            
        #     # 添加网格
        #     ax.grid(True)
            
        #     plt.tight_layout()
        
        return lines
    elif DRAW_MODE == 6:
        for i in range(8):
            fig = plt.figure(figsize=(10, 6))
            figures.append(fig)
            ax = fig.add_subplot(111)
            axes.append(ax)
            
            # 创建初始散点图
            scatter = ax.scatter([], [], c=[], cmap='viridis', s=30, alpha=0.7, edgecolors='black', linewidths=0.5 , vmin=0, vmax=10000)
            scatters.append(scatter)
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Amplitude')
            # 设置标题和标签
            ax.set_title(f'Feature {i+1}: {plot_configs[i]["title"]}')
            ax.set_xlabel('Frame Index')
            ax.set_ylabel(plot_configs[i]["title"])
            
            # 设置坐标轴范围
            ax.set_xlim(0, FRAMES_TO_COLLECT)
            ax.set_ylim(plot_configs[i]['ylim'])
            
            # 添加网格
            ax.grid(True, linestyle='--', alpha=0.3)
            
            plt.tight_layout()
        return scatters
# 3. 更新函数
def update(frame):
    global labeling_in_progress, current_ant1,current_ant2,ant1_back_noise_pre,ant2_back_noise_pre,frame_data_list,current_frame_index,current_frame_count, paused
    
    if not paused: 
        if current_frame_index == len(frame_data_list):
            if current_frame_count == FRAMES_TO_COLLECT:
                if TEST_MODE == 1:
                    output_filename = get_valid_filename()
                    # 保存测试数据到JSON文件
                    test_output = {
                        'mean_noise_level_ant1': test1_data['mean_noise_level_ant1'].tolist(),
                        'mean_noise_level_ant2': test1_data['mean_noise_level_ant2'].tolist(),
                        'snr_ant1': test1_data['snr_ant1'].tolist(),
                        'snr_ant2': test1_data['snr_ant2'].tolist()
                    }
                    with open(output_filename, 'w') as f:
                        json.dump(test_output, f)
                    print(f"测试数据已保存到 {output_filename}")
                    exit(0)
                if TEST_MODE == 2:
                    output_filename = get_valid_filename()
                    # 保存测试数据到JSON文件
                    test_output = {
                        'correlation': test2_data['correlation'].tolist(),
                        'theta': test2_data['theta'].tolist(),
                        'theta_ant1': test2_data['theta_ant1'].tolist(),
                        'theta_ant2': test2_data['theta_ant2'].tolist(),
                        'range_ant1': test2_data['range_ant1'].tolist(),
                        'range_ant2': test2_data['range_ant2'].tolist()
                    }
                    with open(output_filename, 'w') as f:
                        json.dump(test_output, f)
                    print(f"测试数据已保存到 {output_filename}")
                    exit(0)

                # # 所有帧处理完毕，绘制图形
                if DRAW_MODE == 5:

                    # 取一个维度数据计算有效掩码
                    valid_mask = get_valid_mask(list(frame_data.values())[0][:current_frame_count], WINDOW_SIZE, VALID_NUM)
                    for i in range(ORI_FEATURE_NUM):
                        x_data = np.arange(current_frame_count)
                        y_data = list(frame_data.values())[i][:current_frame_count]
                        # 筛选有效数据
                        y_data_process = np.where(valid_mask, y_data, -9999)
                        
                        data_list[i] = y_data_process
                        # 获取衍生特征
                        get_derivative_features(y_data_process, WINDOW_SIZE, derivative_features, i)
                        labeling_in_progress = True
                        
                        # lines[i].set_data(x_data, y_data_process)
                    data_array = np.array(data_list)
                    np.savetxt('../Gesture_Data/Ori_Feature_Data/1DFFT_TEST10.csv', data_array, delimiter=',')
                    # print(f"back derivative_features")
                    # labels = interactive_labeling_with_video(data_list, window_size=1, video_path=VIDEO_FILE_PATH, video_ts_path=TIME_FILE_PATH, view_width=100, step_size=1)
                    # # labels = interactive_labeling(data_list, window_size=20, view_width=100, step_size=1)
                    # print(f"back labels")
                    # derivative_features['labels'] = labels
                    
                    # print(f"finish labels")
                    # # 每个特征保存为一个csv文件，作为训练数据
                    # output_filename = get_valid_filename_4csv()
                    # save_derivative_features_to_csv(derivative_features,output_filename)
                    current_frame_index = -10
                    return lines
                if DRAW_MODE == 6:
                    
                    for i in range(8):
                        # 创建x坐标（帧数）
                        x_data = frame_data[list(frame_data.keys())[i]]['x_coords']
                        # 获取y坐标（特征值）
                        y_data = frame_data[list(frame_data.keys())[i]]['values']
                        # 获取颜色值（幅值）
                        colors = frame_data[list(frame_data.keys())[i]]['amplitudes']
                        
                        # 更新散点图
                        scatters[i].set_offsets(np.column_stack((x_data, y_data)))
                        scatters[i].set_array(np.array(colors))
 
                    return scatters   
                return []
        print(f"Processing frame {current_frame_index}/{len(frame_data_list)} Done frames: {current_frame_count}", end='\r')
        if current_frame_index < 0:
            paused = True
        
        if current_frame_index > len(frame_data_list):
            current_frame_count = 0  # 防止重复绘制
        frame_dict = frame_data_list[current_frame_index]
        raw_frame = frame_dict["frame_data"]
        current_frame_index += 1
        

        if raw_frame and len(raw_frame) == NUM_POINTS * BYTES_PER_POINT * NUM_CHIRPS * NUM_ANTS:
            frame_temp = [i for i in range(len(raw_frame))]

            # 解补码
            for i in range(len(raw_frame)):
                if raw_frame[i] > 127:
                    frame_temp[i] = raw_frame[i] - 256
                else:
                    frame_temp[i] = raw_frame[i]

            ant1_chirps, ant2_chirps = parse_chirp_frame(frame_temp)
            current_ant1 = np.array(ant1_chirps).reshape(NUM_CHIRPS, NUM_POINTS)
            current_ant2 = np.array(ant2_chirps).reshape(NUM_CHIRPS, NUM_POINTS)

            if USE_SLIDING_AVERAGE:
                ant1_chirps = sliding_average(ant1_chirps, 3)
                ant2_chirps = sliding_average(ant2_chirps, 3)

            
                
            # correlation = np.correlate(current_ant1[0], current_ant2[0], mode='full')
            # plt.plot(correlation)
            # plt.show()
            if DRAW_MODE == 0:
                
                line1.set_data(x_index, current_ant1[0])
                line2.set_data(x_index, current_ant2[0])
                return line1, line2

            ant1_frame_rtm = np.zeros((NUM_RANGE_BIN, NUM_CHIRPS))
            ant2_frame_rtm = np.zeros((NUM_RANGE_BIN, NUM_CHIRPS))
            ant1_frame_2dfft = np.zeros((CHIRP_1DFFT_POINT_NUM//2, NUM_CHIRPS))
            ant2_frame_2dfft = np.zeros((CHIRP_1DFFT_POINT_NUM//2, NUM_CHIRPS))

            if USE_CHIRP_1DFFT:

                ant1_chirps = np.fft.fft(current_ant1, n=CHIRP_1DFFT_POINT_NUM, axis=1)
                ant2_chirps = np.fft.fft(current_ant2, n=CHIRP_1DFFT_POINT_NUM, axis=1)
                ant1_frame_rtm = ant1_chirps[:, :NUM_RANGE_BIN]
                ant2_frame_rtm = ant2_chirps[:, :NUM_RANGE_BIN]
                ant1_frame_rtm = np.abs(ant1_frame_rtm)
                ant2_frame_rtm = np.abs(ant2_frame_rtm)

                ant1_frame_2dfft = ant1_chirps[:, :CHIRP_1DFFT_POINT_NUM//2]
                ant2_frame_2dfft = ant2_chirps[:, :CHIRP_1DFFT_POINT_NUM//2]
                ant1_frame_2dfft_amp = np.abs(ant1_frame_2dfft)
                ant2_frame_2dfft_amp = np.abs(ant2_frame_2dfft)
                
                if TEST_MODE == 1:
                    mean_noise_level_ant1 = np.mean(ant1_frame_2dfft_amp)
                    mean_noise_level_ant2 = np.mean(ant2_frame_2dfft_amp)
                    snr_ant1 = 10 * np.log10(np.max(ant1_frame_2dfft_amp) / mean_noise_level_ant1) if mean_noise_level_ant1 > 0 else 0
                    snr_ant2 = 10 * np.log10(np.max(ant2_frame_2dfft_amp) / mean_noise_level_ant2) if mean_noise_level_ant2 > 0 else 0
                    test1_data['mean_noise_level_ant1'] = np.append(test1_data['mean_noise_level_ant1'], mean_noise_level_ant1)
                    test1_data['mean_noise_level_ant2'] = np.append(test1_data['mean_noise_level_ant2'], mean_noise_level_ant2)
                    test1_data['snr_ant1'] = np.append(test1_data['snr_ant1'], snr_ant1)
                    test1_data['snr_ant2'] = np.append(test1_data['snr_ant2'], snr_ant2)
                    current_frame_count += 1
                if TEST_MODE == 2:
                    # correlation = np.correlate([ant1_frame_2dfft_amp[i, :CHIRP_1DFFT_POINT_NUM//2] for i in range(NUM_CHIRPS)], [ant2_frame_2dfft_amp[i, :CHIRP_1DFFT_POINT_NUM//2] for i in range(NUM_CHIRPS)], mode='full')
                    correlations = [np.correlate(ant1_frame_2dfft_amp[i, :], ant2_frame_2dfft_amp[i, :], mode='full') for i in range(NUM_CHIRPS)]
                    correlation = np.mean(correlations, axis=0)

                    index_ant1 = [np.argmax(ant1_frame_2dfft_amp[i, :]) for i in range(NUM_CHIRPS)]
                    index_ant2 = [np.argmax(ant2_frame_2dfft_amp[i, :]) for i in range(NUM_CHIRPS)]

                    phaseDelta = np.array([(np.angle(ant1_frame_2dfft[i, index_ant1[i]]) - np.angle(ant2_frame_2dfft[i, index_ant2[i]])) for i in range(NUM_CHIRPS)])
                    # np.unwrap(phaseDelta)
                    phaseDelta = np.where(phaseDelta < -np.pi, phaseDelta + 2 * np.pi, phaseDelta)
                    phaseDelta = np.where(phaseDelta > np.pi, phaseDelta - 2 * np.pi, phaseDelta)
                    
                    target_theta = np.arcsin(phaseDelta / np.pi)


                    
                    test2_data['correlation'] = np.append(test2_data['correlation'], correlation)
                    test2_data['theta'] = np.append(test2_data['theta'], target_theta)
                    test2_data['theta_ant1'] = np.append(test2_data['theta_ant1'], np.array([np.angle(ant1_frame_2dfft[i, index_ant1[i]]) for i in range(NUM_CHIRPS)]))
                    test2_data['theta_ant2'] = np.append(test2_data['theta_ant2'], np.array([np.angle(ant2_frame_2dfft[i, index_ant2[i]]) for i in range(NUM_CHIRPS)]))
                    test2_data['range_ant1'] = np.append(test2_data['range_ant1'], np.array(index_ant1) * RANGE_RES)
                    test2_data['range_ant2'] = np.append(test2_data['range_ant2'], np.array(index_ant2) * RANGE_RES)
                    current_frame_count += 1

                # 转置用于画图
                ant1_frame_rtm = ant1_frame_rtm.T
                ant2_frame_rtm = ant2_frame_rtm.T
                
            # 更新数据
            if DRAW_MODE == 1:
                ant1_data = ant1_frame_rtm
                ant2_data = ant2_frame_rtm
                mesh1.set_array(ant1_data.ravel())
                mesh2.set_array(ant2_data.ravel())
                return mesh1, mesh2
            if USE_CHIRP_2DFFT:

                ant1_frame_2dfft = np.fft.fftshift(np.fft.fft(ant1_frame_2dfft, n=CHIRP_2DFFT_POINT_NUM, axis=0), axes=0)
                ant2_frame_2dfft = np.fft.fftshift(np.fft.fft(ant2_frame_2dfft, n=CHIRP_2DFFT_POINT_NUM, axis=0), axes=0)
                ant1_frame_4_theta = ant1_frame_2dfft
                ant2_frame_4_theta = ant2_frame_2dfft
                
                ant1_frame_2dfft = np.abs(ant1_frame_2dfft)
                ant2_frame_2dfft = np.abs(ant2_frame_2dfft)
                
                # 硬幅值消除
                ant1_frame_2dfft = np.where(ant1_frame_2dfft < 200, 0, ant1_frame_2dfft)
                ant2_frame_2dfft = np.where(ant2_frame_2dfft < 200, 0, ant2_frame_2dfft)
                # 相量均值相消法
                ant1_frame_2dfft = ant1_frame_2dfft - ant1_frame_2dfft.mean(axis=1, keepdims=True)
                ant2_frame_2dfft = ant2_frame_2dfft - ant2_frame_2dfft.mean(axis=1, keepdims=True)
                # 零速通道置零法
                ant1_frame_2dfft[CHIRP_2DFFT_POINT_NUM//2,:] = 0
                ant2_frame_2dfft[CHIRP_2DFFT_POINT_NUM//2,:] = 0
                # 滤除背景噪声
                ant1_back_noise = mean_non_zero(ant1_frame_2dfft) * BACK_NOISE_FACTOR
                ant2_back_noise = mean_non_zero(ant2_frame_2dfft) * BACK_NOISE_FACTOR
                ant1_frame_2dfft = ant1_frame_2dfft - ant1_back_noise_pre
                ant2_frame_2dfft = ant2_frame_2dfft - ant2_back_noise_pre
                
                ant1_back_noise_pre = np.full((NUM_CHIRPS, CHIRP_1DFFT_POINT_NUM//2), ant1_back_noise)  # 更新背景噪声
                ant2_back_noise_pre = np.full((NUM_CHIRPS, CHIRP_1DFFT_POINT_NUM//2), ant2_back_noise)  # 更新背景噪声
                #去负数
                ant1_frame_2dfft = np.clip(ant1_frame_2dfft, 0, None)
                ant2_frame_2dfft = np.clip(ant2_frame_2dfft, 0, None)
                # 多普勒维度插值

            if DRAW_MODE == 2:
                ant1_data = ant1_frame_2dfft
                ant2_data = ant2_frame_2dfft
                mesh1.set_array(ant1_data.ravel())
                mesh2.set_array(ant2_data.ravel())
                return mesh1, mesh2
            
            
            if USE_CFAR:
                # CFAR
                ant1_coords, noise_level = cfar_2d(ant1_frame_2dfft, NumTrain, NumGuard, Threshold, type="CrossMinMean")
                ant2_coords, _ = cfar_2d(ant2_frame_2dfft, NumTrain, NumGuard, Threshold, type="CrossOS")
                ant1_cfar_result = np.zeros_like(ant1_frame_2dfft)
                ant2_cfar_result = np.zeros_like(ant2_frame_2dfft)
                ant1_x_coords = ant1_coords[:, 1].astype(int)  # 横坐标（列索引）
                ant1_y_coords = ant1_coords[:, 0].astype(int)  # 纵坐标（行索引）
                ant2_x_coords = ant2_coords[:, 1].astype(int)  # 横坐标（列索引）
                ant2_y_coords = ant2_coords[:, 0].astype(int)  # 纵坐标（行索引）
                height, width = ant1_frame_2dfft.shape
                ant1_valid_mask = (ant1_x_coords >= 0) & (ant1_x_coords < width) & (ant1_y_coords >= 0) & (ant1_y_coords < height)
                ant1_cfar_result[ant1_y_coords[ant1_valid_mask], ant1_x_coords[ant1_valid_mask]] = ant1_frame_2dfft[ant1_y_coords[ant1_valid_mask], ant1_x_coords[ant1_valid_mask]]
                ant2_valid_mask = (ant2_x_coords >= 0) & (ant2_x_coords < width) & (ant2_y_coords >= 0) & (ant2_y_coords < height)
                ant2_cfar_result[ant2_y_coords[ant2_valid_mask], ant2_x_coords[ant2_valid_mask]] = ant2_frame_2dfft[ant2_y_coords[ant2_valid_mask], ant2_x_coords[ant2_valid_mask]]
                
            if USE_GESTURE_FEATURE:
                # --------------------------------------先跳过CFAR------------------------------·----------------#
                # 只保留前距离单元前10的目标,索引由限制后的幅值图谱获取
                ant1_frame_feature = ant1_frame_2dfft[:, :NUM_RANGE_BIN] if not USE_CFAR else ant1_cfar_result[:, :NUM_RANGE_BIN]
                ant2_frame_feature = ant2_frame_2dfft[:, :NUM_RANGE_BIN] if not USE_CFAR else ant2_cfar_result[:, :NUM_RANGE_BIN]
                # ant1_frame_4_theta = ant1_frame_4_theta[:, :NUM_RANGE_BIN]
                # ant2_frame_4_theta = ant2_frame_4_theta[:, :NUM_RANGE_BIN]
                

                ant1_nonzero_indices = np.argwhere(ant1_frame_feature > 0)
                
                max_row = ant1_nonzero_indices[:, 0]
                max_col = ant1_nonzero_indices[:, 1]
                
                current_frame_count += 1
                if DRAW_MODE == 5:
                    # 提所需单元格中的最大幅值
                    max_row, max_col = np.unravel_index(np.argmax(ant1_frame_feature), ant1_frame_feature.shape)
                if USE_CFAR:
                    if DRAW_MODE == 6:
                        max_col = ant1_coords[:, 1]
                        max_row = ant1_coords[:, 0]
                # 无人时，无效数据为-9999
                
                
                
                # 无人时，无效数据为-9999
                if(max_row == 0 and max_col == 0):
                    target_range = -9999
                    target_vec = -9999
                    target_theta = -9999
                    target_x = -9999
                    target_y = -9999
                    target_snr = -9999
                    target_vx = -9999
                    target_vy = -9999
                    weighted_doppler = -9999
                    instant_energy = -9999
                    weighted_range = -9999
                else:
                    # 在有效距离和速度范围内
                    use_flag = 1 if (max_col * RANGE_RES) < MAX_RANGE and (((max_row-CHIRP_2DFFT_POINT_NUM//2) * VEC_RES) < MAX_VEL and ((max_row-CHIRP_2DFFT_POINT_NUM//2) * VEC_RES) > MIN_VEL) else 0
                    
                    if use_flag == 1:
                        target_range = max_col * RANGE_RES
                        target_vec = (max_row-CHIRP_2DFFT_POINT_NUM//2) * VEC_RES
                        # 测角 单位是弧度
                        phaseDelta = np.angle(ant1_frame_4_theta[max_row, max_col]) - np.angle(ant2_frame_4_theta[max_row, max_col])
                        phaseDelta = np.where(phaseDelta < -np.pi, phaseDelta + 2 * np.pi, phaseDelta)
                        phaseDelta = np.where(phaseDelta > np.pi, phaseDelta - 2 * np.pi, phaseDelta)
                        target_theta = np.arcsin(phaseDelta / np.pi)

                        # 获取x轴和y轴数据
                        target_x = target_range * np.cos(target_theta)
                        target_y = target_range * np.sin(target_theta)
                        # 获取SNR信息,CFAR结果中最大值与均值数的比值
                        target_snr = ant1_frame_2dfft[max_row, max_col]/np.mean(ant1_frame_2dfft) if len(ant1_frame_2dfft) > 0 else np.array([])
                        # 获取Vx Vy信息
                        target_vx = target_vec * np.cos(target_theta)
                        target_vy = target_vec * np.sin(target_theta)
                        # 获取加权多普勒
                        weighted_doppler = np.sum(ant1_frame_2dfft[max_row, max_col]*target_vec)/np.sum(ant1_frame_2dfft[max_row, max_col])
                        # 获取瞬间能量
                        instant_energy = np.sum(ant1_frame_2dfft[max_row, max_col])
                        # 加权距离
                        weighted_range = np.sum(ant1_frame_2dfft[max_row, max_col]*target_range)/np.sum(ant1_frame_2dfft[max_row, max_col])
                    else:
                        target_range = -9999
                        target_vec = -9999
                        target_theta = -9999
                        target_x = -9999
                        target_y = -9999
                        target_snr = -9999
                        target_vx = -9999
                        target_vy = -9999
                        weighted_doppler = -9999
                        instant_energy = -9999
                        weighted_range = -9999
                    
                if DRAW_MODE == 3:
                    ant1_data = ant1_cfar_result
                    ant2_data = ant2_cfar_result
                    mesh1.set_array(ant1_data.ravel())
                    mesh2.set_array(ant2_data.ravel())
                    return mesh1, mesh2
                if DRAW_MODE == 4:
                    scatter.set_offsets(np.column_stack((target_x, target_y)))  # 更新散点图数据
                    return scatter,
                if DRAW_MODE == 5:
                    # 存储当前帧的数据
                    if current_frame_count < FRAMES_TO_COLLECT:
                        frame_data['range'][current_frame_count] = target_range
                        frame_data['velocity'][current_frame_count] = target_vec
                        frame_data['theta'][current_frame_count] = np.degrees(target_theta)
                        # frame_data['snr'][current_frame_count] = target_snr
                        # frame_data['x'][current_frame_count] = target_x
                        # frame_data['y'][current_frame_count] = target_y
                        # frame_data['vx'][current_frame_count] = target_vx
                        # frame_data['vy'][current_frame_count] = target_vy
                        # frame_data['weighted_doppler'][current_frame_count] = weighted_doppler
                        frame_data['instant_energy'][current_frame_count] = instant_energy
                        # frame_data['weighted_range'][current_frame_count] = weighted_range
                        # print(f"已处理帧数: {current_frame_count+1}")
                        # current_frame_count += 1
                if DRAW_MODE == 6:
                    if current_frame_count < FRAMES_TO_COLLECT:
                        frame_data['range']['values'] = np.append(frame_data['range']['values'], target_range)
                        frame_data['range']['amplitudes'] = np.append(frame_data['range']['amplitudes'], ant1_frame_2dfft[max_row, max_col])
                        
                        frame_data['velocity']['values'] = np.append(frame_data['velocity']['values'], target_vec)
                        frame_data['velocity']['amplitudes'] = np.append(frame_data['velocity']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['theta']['values'] = np.append(frame_data['theta']['values'], target_theta)
                        frame_data['theta']['amplitudes'] = np.append(frame_data['theta']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['snr']['values'] = np.append(frame_data['snr']['values'], target_snr)
                        frame_data['snr']['amplitudes'] = np.append(frame_data['snr']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['x']['values'] = np.append(frame_data['x']['values'], target_x)
                        frame_data['x']['amplitudes'] = np.append(frame_data['x']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['y']['values'] = np.append(frame_data['y']['values'], target_y)
                        frame_data['y']['amplitudes'] = np.append(frame_data['y']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['vx']['values'] = np.append(frame_data['vx']['values'], target_vx)
                        frame_data['vx']['amplitudes'] = np.append(frame_data['vx']['amplitudes'], ant1_frame_2dfft[max_row, max_col])

                        frame_data['vy']['values'] = np.append(frame_data['vy']['values'], target_vy)
                        frame_data['vy']['amplitudes'] = np.append(frame_data['vy']['amplitudes'], ant1_frame_2dfft[max_row, max_col])
                        
                        for i in range(len(target_range)):
                            frame_data['range']['x_coords'] = np.append(frame_data['range']['x_coords'], current_frame_count)
                            frame_data['velocity']['x_coords'] = np.append(frame_data['velocity']['x_coords'], current_frame_count)
                            frame_data['theta']['x_coords'] = np.append(frame_data['theta']['x_coords'], current_frame_count)
                            frame_data['snr']['x_coords'] = np.append(frame_data['snr']['x_coords'], current_frame_count)
                            frame_data['x']['x_coords'] = np.append(frame_data['x']['x_coords'], current_frame_count)
                            frame_data['y']['x_coords'] = np.append(frame_data['y']['x_coords'], current_frame_count)
                            frame_data['vx']['x_coords'] = np.append(frame_data['vx']['x_coords'], current_frame_count)
                            frame_data['vy']['x_coords'] = np.append(frame_data['vy']['x_coords'], current_frame_count)
                        print(f"已处理帧数: {current_frame_count+1}")
                        current_frame_count += 1

    if DRAW_MODE == 0:
        return line1, line2
    elif DRAW_MODE == 1:
        return mesh1, mesh2
    elif DRAW_MODE == 2:
        return mesh1, mesh2
    elif DRAW_MODE == 3:
        return mesh1, mesh2
    elif DRAW_MODE == 4:
        return scatter,
    elif DRAW_MODE == 5:
        return lines
    elif DRAW_MODE == 6:
        return scatters



# 获取衍生特征
def get_derivative_features(data, window_size, derivative_features, ori_feature_index, invalid_val=-9999):

    data = np.array(data)
    n = len(data)
    result = []

    for i in range(n - window_size + 1):
        window = data[i:i + window_size]
        # 找出最长连续有效子序列
        longest_seq = []
        current_seq = []
        
        for val in window:
            if val != invalid_val:
                current_seq.append(val)
            else:
                if len(current_seq) > len(longest_seq):
                    longest_seq = current_seq
                current_seq = []
        # 检查结尾是否是最长的
        if len(current_seq) > len(longest_seq):
            longest_seq = current_seq
        # 一个窗添加一组值
        if len(longest_seq) > 0:
            derivative_features['mean'][ori_feature_index][i] = mean_value(longest_seq)
            derivative_features['median'][ori_feature_index][i] = median_value(longest_seq)
            derivative_features['variance'][ori_feature_index][i] = variance_value(longest_seq)
            derivative_features['std'][ori_feature_index][i] = std_value(longest_seq)
            derivative_features['range'][ori_feature_index][i] = range_value(longest_seq)
            derivative_features['zero_crossing'][ori_feature_index][i] = zero_crossing_rate(longest_seq)
            derivative_features['mean_deviation'][ori_feature_index][i] = mean_absolute_deviation(longest_seq)
            derivative_features['length'][ori_feature_index][i] = length_feature(longest_seq)
            derivative_features['curvature'][ori_feature_index][i] = curvature_feature(longest_seq)
            derivative_features['convexity'][ori_feature_index][i] = convexity_feature(longest_seq)
            derivative_features['slope'][ori_feature_index][i] = slope_feature(longest_seq)
            derivative_features['bounding_box'][ori_feature_index][i] = bounding_box_feature(longest_seq)
        else:
            # 没有有效值就置为无效值
            derivative_features['mean'][ori_feature_index][i] = -9999
            derivative_features['median'][ori_feature_index][i] = -9999
            derivative_features['variance'][ori_feature_index][i] = -9999
            derivative_features['std'][ori_feature_index][i] = -9999
            derivative_features['range'][ori_feature_index][i] = -9999
            derivative_features['zero_crossing'][ori_feature_index][i] = -9999
            derivative_features['mean_deviation'][ori_feature_index][i] = -9999
            derivative_features['length'][ori_feature_index][i] = -9999
            derivative_features['curvature'][ori_feature_index][i] = -9999
            derivative_features['convexity'][ori_feature_index][i] = -9999
            derivative_features['slope'][ori_feature_index][i] = -9999
            derivative_features['bounding_box'][ori_feature_index][i] = -9999
    
    return np.array(result)
# 打标签
# def interactive_labeling(data_list, window_size):
#     import matplotlib.pyplot as plt
#     import matplotlib.colors as mcolors
#     import numpy as np

#     pic_num = len(data_list)
#     data_length = len(data_list[0])
#     labels = np.zeros(data_length - window_size + 1, dtype=int)

#     current_pic = 0
#     start_idx = 0
#     current_label = None

#     color_map = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())

#     plt.ion()  # 非阻塞模式
#     fig, ax = plt.subplots()
#     fig.canvas.manager.set_window_title("Interactive Labeling")

#     def update_display():
#         ax.clear()
#         signal = data_list[current_pic]
#         ax.plot(signal, lw=1)
#         ax.axvspan(start_idx, start_idx + window_size, color='orange', alpha=0.5)
#         for i, label in enumerate(labels):
#             if label != 0:
#                 color = color_map[(label - 1) % len(color_map)]
#                 ax.axvspan(i, i + window_size, color=color, alpha=0.1)
        
#         ax.set_title(f"{plot_configs[current_pic]["title"]} {current_pic+1}/{pic_num} | Label Mode: {current_label}")
#         ax.set_ylim(plot_configs[current_pic]['vmin'], plot_configs[current_pic]['vmax'])
        
#         fig.canvas.draw_idle()

#     def on_key(event):
#         nonlocal start_idx, current_label, current_pic
#         if event.key == 'right':
#             start_idx = min(start_idx + 1, data_length - window_size)
#         elif event.key == 'left':
#             start_idx = max(start_idx - 1, 0)
#         elif event.key in '123456789':
#             current_label = int(event.key)
#             labels[start_idx] = current_label
#             # print(f"Label {current_label} at {start_idx}")
#         elif event.key == 'up':
#             current_pic = (current_pic + 1) % pic_num
#         elif event.key == 'down':
#             current_pic = (current_pic - 1) % pic_num
#         elif event.key == 'p':
#             for i in range(0, len(labels), 20):
#                 print(labels[i:i + 20])
#         elif event.key == 'q':
#             plt.close(fig)
#         update_display()

#     fig.canvas.mpl_connect('key_press_event', on_key)
#     update_display()
#     plt.show(block=True)  # 阻塞仅对这个窗口，其他窗口不受影响

#     return labels


# 闪退
# def interactive_labeling_with_video(data_list, window_size, video_path, video_ts_path,
#                                     frame_interval=0.05, view_width=100, step_size=None):
#     """
#     多图 + 视频同步交互标注工具（窗口移动时视频帧同步更新）
#     """
#     import matplotlib.pyplot as plt
#     import matplotlib.colors as mcolors
#     import numpy as np
#     import cv2
#     import json
#     import time

#     if step_size is None:
#         step_size = max(1, window_size // 2)

#     pic_num = len(data_list)
#     data_length = len(data_list[0])
#     labels = np.zeros(data_length - window_size + 1, dtype=int)

#     current_pic = 0
#     start_idx = 0
#     current_label = None
#     view_start = 0
#     view_end = view_width

#     color_map = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())

#     # ---------- 加载视频 ----------
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise RuntimeError(f"❌ 无法打开视频 {video_path}")

#     with open(video_ts_path, 'r') as f:
#         video_timestamps = json.load(f)
#     video_timestamps = np.array(video_timestamps)

#     n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     print(f"🎥 加载视频 {video_path}, 共 {n_frames} 帧, 时间戳数 {len(video_timestamps)}")

#     # ---------- 初始化图表 ----------
#     plt.ion()
#     fig, (ax_signal, ax_video) = plt.subplots(1, 2, figsize=(14, 5))
#     fig.canvas.manager.set_window_title("Interactive Labeling + Video")

#     # 初始化视频显示
#     img_display = None

#     def get_frame_by_time(target_time):
#         """根据目标时间取最近帧"""
#         idx = int(np.argmin(np.abs(video_timestamps - target_time)))
#         idx = np.clip(idx, 0, n_frames - 1)
#         cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#         cap.grab()  # 强制推进到正确帧
#         ret, frame = cap.retrieve()
#         if not ret:
#             return np.zeros((480, 640, 3), dtype=np.uint8), idx
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         return frame_rgb, idx

#     def update_display(frame):
#         nonlocal img_display

#         # ---------- 更新信号 ----------
#         ax_signal.clear()
#         signal = data_list[current_pic]
#         signal_view = signal[view_start:view_end]
#         ax_signal.plot(np.arange(view_start, view_end), signal_view, lw=1)

#         # 当前标注窗口
#         ax_signal.axvspan(start_idx, start_idx + window_size, color='orange', alpha=0.5)

#         # 绘制已标注区域
#         for i, label in enumerate(labels):
#             if label != 0:
#                 color = color_map[(label - 1) % len(color_map)]
#                 ax_signal.axvspan(i, i + window_size, color=color, alpha=0.1)

#         ax_signal.set_title(f"Signal {current_pic+1}/{pic_num} | Label: {current_label}")
#         ax_signal.set_xlim(view_start, view_end)
#         ax_signal.set_ylim(np.min(signal), np.max(signal))

#         # ---------- 同步视频 ----------
#         target_time = start_idx * frame_interval
#         frame_rgb, idx = get_frame_by_time(target_time)
        
#         # 更新视频显示
#         ax_video.clear()
#         img_display = ax_video.imshow(frame_rgb)
#         ax_video.axis('off')
#         ax_video.set_title(f"Video (t={target_time:.2f}s, idx={idx})")

#         return [img_display]  # 返回需要更新的artist列表

#     def on_key(event):
#         nonlocal start_idx, current_label, current_pic, view_start, view_end

#         if event.key in ['right', 'd']:
#             start_idx = min(start_idx + step_size, data_length - window_size)
#             if start_idx + window_size > view_end:
#                 shift = start_idx + window_size - view_end
#                 view_start = min(view_start + shift, data_length - view_width)
#                 view_end = view_start + view_width

#         elif event.key in ['left', 'a']:
#             start_idx = max(start_idx - step_size, 0)
#             if start_idx < view_start:
#                 shift = view_start - start_idx
#                 view_start = max(view_start - shift, 0)
#                 view_end = view_start + view_width

#         elif event.key in '123456789':
#             current_label = int(event.key)
#             labels[start_idx] = current_label

#         elif event.key == 'up':
#             current_pic = (current_pic + 1) % pic_num
#         elif event.key == 'down':
#             current_pic = (current_pic - 1) % pic_num
#         elif event.key == 'p':
#             print(labels)
#         elif event.key == 'q':
#             plt.close('all')
#             return

#         # 触发更新
#         fig.canvas.draw_idle()

#     # 连接键盘事件
#     fig.canvas.mpl_connect('key_press_event', on_key)
    
#     # 创建动画
#     ani = FuncAnimation(fig, update_display, interval=50, blit=True, cache_frame_data=False)
    
#     # 显示窗口
#     plt.show()
    
#     # 清理资源
#     cap.release()
#     plt.close('all')

#     return labels

# 无法更新视频
def interactive_labeling_with_video(data_list, window_size, video_path, video_ts_path,
                                    frame_interval=0.05, view_width=100, step_size=None):
    """
    多图 + 视频同步交互标注工具（窗口移动时视频帧同步更新）
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    import cv2
    import json
    import time

    if step_size is None:
        step_size = max(1, window_size // 2)

    pic_num = len(data_list)
    data_length = len(data_list[0])
    labels = np.zeros(data_length - window_size + 1, dtype=int)

    current_pic = 0
    start_idx = 0
    current_label = None
    view_start = 0
    view_end = view_width

    color_map = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())

    # ---------- 加载视频 ----------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"❌ 无法打开视频 {video_path}")

    with open(video_ts_path, 'r') as f:
        video_timestamps = json.load(f)
    video_timestamps = np.array(video_timestamps)

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎥 加载视频 {video_path}, 共 {n_frames} 帧, 时间戳数 {len(video_timestamps)}")

    # ---------- 初始化图表 ----------
    plt.ion()
    fig, (ax_signal, ax_video) = plt.subplots(1, 2, figsize=(14, 5))
    fig.canvas.manager.set_window_title("Interactive Labeling + Video")

    img_display = None

    def get_frame_by_time(target_time):
        """根据目标时间取最近帧"""
        idx = int(np.argmin(np.abs(video_timestamps - target_time)))
        idx = np.clip(idx, 0, n_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        cap.grab()  # 强制推进到正确帧
        ret, frame = cap.retrieve()
        if not ret:
            # 修改这里：同时返回frame和idx
            return np.zeros((480, 640, 3), dtype=np.uint8), idx
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb, idx


    def update_display():
        nonlocal img_display

        # ---------- 更新信号 ----------
        ax_signal.clear()
        signal = data_list[current_pic]
        signal_view = signal[view_start:view_end]
        ax_signal.plot(np.arange(view_start, view_end), signal_view, lw=1)

        # 当前标注窗口
        ax_signal.axvspan(start_idx, start_idx + window_size, color='orange', alpha=0.5)

        # 绘制已标注区域
        for i, label in enumerate(labels):
            if label != 0:
                color = color_map[(label - 1) % len(color_map)]
                ax_signal.axvspan(i, i + window_size, color=color, alpha=0.1)

        ax_signal.set_title(f"Signal {current_pic+1}/{pic_num} | Label: {current_label}")
        ax_signal.set_xlim(view_start, view_end)
        ax_signal.set_ylim(np.min(signal), np.max(signal))

        # ---------- 同步视频 ----------
        target_time = start_idx * frame_interval
        frame_rgb, idx = get_frame_by_time(target_time)
        ax_video.clear()
        img_display = ax_video.imshow(frame_rgb)
        ax_video.axis('off')
        ax_video.set_title(f"Video (t={target_time:.2f}s, idx={idx})")

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    def on_key(event):
        nonlocal start_idx, current_label, current_pic, view_start, view_end

        if event.key in ['right', 'd']:
            start_idx = min(start_idx + step_size, data_length - window_size)
            if start_idx + window_size > view_end:
                shift = start_idx + window_size - view_end
                view_start = min(view_start + shift, data_length - view_width)
                view_end = view_start + view_width

        elif event.key in ['left', 'a']:
            start_idx = max(start_idx - step_size, 0)
            if start_idx < view_start:
                shift = view_start - start_idx
                view_start = max(view_start - shift, 0)
                view_end = view_start + view_width

        elif event.key in '123456789':
            current_label = int(event.key)
            labels[start_idx] = current_label

        elif event.key == 'up':
            current_pic = (current_pic + 1) % pic_num
        elif event.key == 'down':
            current_pic = (current_pic - 1) % pic_num
        elif event.key == 'p':
            print(labels)
        elif event.key == 'q':
            plt.close(fig)
            return

        update_display()

    fig.canvas.mpl_connect('key_press_event', on_key)
    update_display()
    plt.show(block=True)
    cap.release()

    return labels


# 保存为CSV文件
def save_to_csv(derivative_features, filename):

    try:
        # 将字典转换为DataFrame
        df = pd.DataFrame(derivative_features)
        
        # 保存到CSV文件
        df.to_csv(filename, index=False)
        return True
    except Exception as e:
        print(f"保存文件时出错: {e}")
        return False
    
# 衍生特征计算
def mean_value(ts):
    # 均值
    return np.mean(ts)

def median_value(ts):
    # 中位数
    return np.median(ts)

def variance_value(ts):
    # 方差
    return np.var(ts)

def std_value(ts):
    # 标准差
    return np.std(ts)

def range_value(ts):
    # 极差
    return np.max(ts) - np.min(ts)


def zero_crossing_rate(ts):
    # 过零率
    sign = np.sign(ts)
    zero_crossings = np.where(np.diff(sign))[0]
    return len(zero_crossings) / len(ts)

def mean_absolute_deviation(ts):
    # 平均绝对偏差
    return np.mean(np.abs(ts - np.mean(ts)))


def length_feature(ts):
    # 时间序列长度
    return len(ts)

def curvature_feature(ts):

    # 检查序列长度是否足够
    if len(ts) < 2:
        return 0
    
    try:
        # 计算一阶和二阶导数
        dx = np.gradient(ts)
        ddx = np.gradient(dx)
        # 计算曲率
        curvature = np.abs(ddx) / np.power(1 + np.power(dx, 2), 1.5)
        return np.mean(curvature)
    except:
        # 如果计算失败返回0
        return 0


def convexity_feature(ts):
    if len(ts) < 2:
        return 0
    # 凸性
    # 计算一阶和二阶导数
    ddx = np.gradient(np.gradient(ts))
    # 计算凸性
    convex_points = np.sum(ddx > 0)
    return convex_points / len(ts)

def slope_feature(ts):
    # 斜率
    if len(ts) <= 1:  # 如果序列长度小于等于1，返回0
        return 0
    diff = np.max(ts) - np.min(ts)
    if diff == 0:  # 如果首尾值相等，返回0
        return 0
    return diff / (np.argmax(ts) - np.argmin(ts))


def bounding_box_feature(ts):
    # 边界框特征
    return len(ts) * (np.max(ts) - np.min(ts))

# 获取有效数据的掩码
def get_valid_mask(data, window_size, min_valid):

    # 转换为numpy数组以便处理
    data = np.array(data, dtype=float)
    # 创建一个与输入相同形状的布尔数组，初始化为False
    mask = np.zeros_like(data, dtype=bool)
    
    # 创建一个掩码，表示哪些位置是有效值
    valid_mask = (data != -9999)
    
    # 找到所有有效值的位置
    valid_indices = np.where(valid_mask)[0]
    
    # 如果没有有效值，直接返回全False的掩码
    if len(valid_indices) == 0:
        return mask
    
    # 找到所有连续有效值的段
    # 计算有效值索引之间的差
    diff = np.diff(valid_indices)
    # 找到差大于1的位置，这些是连续段的边界
    # 连续段的差是等于1的
    boundaries = np.where(diff > 1)[0]
    
    # 添加开始和结束的边界
    segments = np.split(valid_indices, boundaries + 1)
    
    # 处理每个连续段
    for segment in segments:
        # 如果连续有效值的数量小于min_valid，跳过
        if len(segment) < min_valid:
            continue
        # 长度满足要求就标记为True
        mask[segment] = True    
    
    return mask


def merge_slices(slices):
    # 将slices中的所有元素合并成一个列表
    return list(itertools.chain.from_iterable(slices))
def parse_chirp_frame(frame):
    # 定义两个空列表，用于存储两个天线的数据
    ant1_chirps = []
    ant2_chirps = []
    # 遍历frame，每次取NUM_ANTS * NUM_POINTS个数据
    for i in range(0, len(frame), NUM_ANTS * NUM_POINTS):
        # 将frame中的数据按NUM_POINTS个一组，分别存储到ant1_chirps和ant2_chirps中
        ant1_chirps.append(frame[i:i + NUM_POINTS])
        ant2_chirps.append(frame[i + NUM_POINTS:i + 2 * NUM_POINTS])
    # for i in range(NUM_POINTS):
    #     print(f"收到帧: {chirp_data[i]},序号: {i}")
    # 将ant1_chirps和ant2_chirps中的数据合并
    ant1_chirps = merge_slices(ant1_chirps)
    ant2_chirps = merge_slices(ant2_chirps)
    # 返回合并后的数据
    return ant1_chirps, ant2_chirps

def cfar_2d(mat, numTrain, numGuard, threshold, type="CrossMean"):
    numTrain = np.array(numTrain)
    numGuard = np.array(numGuard)

    shape = np.array([1, 1]) + 2 * numTrain + 2 * numGuard
    convKernel = np.zeros(shape)

    # CA-CFAR,十字形状
    if type == "CrossMean":
        convKernel[: numTrain[0], np.floor_divide(shape[1], 2)] = 1
        convKernel[-numTrain[0] :, np.floor_divide(shape[1], 2)] = 1
        convKernel[np.floor_divide(shape[0], 2), : numTrain[1]] = 1
        convKernel[np.floor_divide(shape[0], 2), -numTrain[1] :] = 1
        convKernel /= np.sum(convKernel)
        noise_level = convolve2d(mat, convKernel, mode="same", boundary="wrap")
        coords = np.argwhere(mat / noise_level > threshold)
    elif type == "CrossMaxMean":
        coords, noise_level = cfar_2d_CrossMaxMean(mat, numTrain, numGuard, threshold)
    elif type == "CrossMinMean":
        coords, noise_level = cfar_2d_CrossMinMean(mat, numTrain, numGuard, threshold)
    elif type == "CrossOS":
        coords, noise_level = cfar_2d_CrossOS(mat, numTrain, numGuard, threshold, K=2)
    else:
        raise NotImplementedError("unKnown CFAR type.")

    return coords, noise_level
def cfar_2d_CrossOS(mat, numTrain, numGuard, threshold, K):
    # K为取第K大的均值
    padWidth = np.array([numTrain[0] + numGuard[0], numTrain[1] + numGuard[1]])
    padded_mat = np.pad(
        mat,
        pad_width=((numTrain[0] + numGuard[0], numTrain[0] + numGuard[0]), (numTrain[1] + numGuard[1], numTrain[1] + numGuard[1])),
        mode="wrap",
    )
    trainMean = np.zeros(shape=(4, mat.shape[0], mat.shape[1]))  # 多加一个维度用来保存四个分支的均值

    # 计算维度0方向上训练单元的和
    prefixSum0 = np.zeros(shape=(mat.shape[0] + 1 + padWidth[0] * 2, mat.shape[1]))
    prefixSum0[1:, :] = np.cumsum(padded_mat[:, padWidth[1] : -padWidth[1]], axis=0)
    numCell = numTrain[0]
    trainSum0_full = (prefixSum0[numCell:, :] - prefixSum0[:-numCell, :]) / numCell
    trainMean[0] = trainSum0_full[: mat.shape[0], :]
    trainMean[1] = trainSum0_full[-mat.shape[0] :, :]

    # 计算维度1方向上训练单元的和
    prefixSum1 = np.zeros(shape=(mat.shape[0], mat.shape[1] + 1 + padWidth[1] * 2))
    prefixSum1[:, 1:] = np.cumsum(padded_mat[padWidth[0] : -padWidth[0], :], axis=1)
    numCell = numTrain[1]
    trainSum1_full = (prefixSum1[:, numCell:] - prefixSum1[:, :-numCell]) / numCell
    trainMean[2] = trainSum1_full[:, : mat.shape[1]]
    trainMean[3] = trainSum1_full[:, -mat.shape[1] :]

    # 取四个分支中均值第K大的作为噪声水平
    noiselevel = np.partition(trainMean, -K, axis=0)

    coords = np.argwhere(mat / noiselevel > threshold)
    return coords, noiselevel
def cfar_2d_CrossMaxMean(mat, numTrain, numGuard, threshold):
    padWidth = np.array([numTrain[0] + numGuard[0], numTrain[1] + numGuard[1]])
    padded_mat = np.pad(
        mat,
        pad_width=((numTrain[0] + numGuard[0], numTrain[0] + numGuard[0]), (numTrain[1] + numGuard[1], numTrain[1] + numGuard[1])),
        mode="wrap",
    )
    trainMean = np.zeros(shape=(4, mat.shape[0], mat.shape[1]))  # 多加一个维度用来保存四个分支的均值

    # 计算维度0方向上训练单元的和
    prefixSum0 = np.zeros(shape=(mat.shape[0] + 1 + padWidth[0] * 2, mat.shape[1]))
    prefixSum0[1:, :] = np.cumsum(padded_mat[:, padWidth[1] : -padWidth[1]], axis=0)
    numCell = numTrain[0]
    trainSum0_full = (prefixSum0[numCell:, :] - prefixSum0[:-numCell, :]) / numCell
    trainMean[0] = trainSum0_full[: mat.shape[0], :]
    trainMean[1] = trainSum0_full[-mat.shape[0] :, :]

    # 计算维度1方向上训练单元的和
    prefixSum1 = np.zeros(shape=(mat.shape[0], mat.shape[1] + 1 + padWidth[1] * 2))
    prefixSum1[:, 1:] = np.cumsum(padded_mat[padWidth[0] : -padWidth[0], :], axis=1)
    numCell = numTrain[1]
    trainSum1_full = (prefixSum1[:, numCell:] - prefixSum1[:, :-numCell]) / numCell
    trainMean[2] = trainSum1_full[:, : mat.shape[1]]
    trainMean[3] = trainSum1_full[:, -mat.shape[1] :]

    # 取四个分支中均值最大的作为噪声水平
    noiselevel = np.max(trainMean, axis=0)

    coords = np.argwhere(mat / noiselevel > threshold)
    return coords, noiselevel
def cfar_2d_CrossMinMean(mat, numTrain, numGuard, threshold):
    padWidth = np.array([numTrain[0] + numGuard[0], numTrain[1] + numGuard[1]])
    padded_mat = np.pad(
        mat,
        pad_width=((numTrain[0] + numGuard[0], numTrain[0] + numGuard[0]), (numTrain[1] + numGuard[1], numTrain[1] + numGuard[1])),
        mode="wrap",
    )
    trainMean = np.zeros(shape=(4, mat.shape[0], mat.shape[1]))  # 多加一个维度用来保存四个分支的均值

    # 计算维度0方向上训练单元的和
    prefixSum0 = np.zeros(shape=(mat.shape[0] + 1 + padWidth[0] * 2, mat.shape[1]))
    prefixSum0[1:, :] = np.cumsum(padded_mat[:, padWidth[1] : -padWidth[1]], axis=0)
    numCell = numTrain[0]
    trainSum0_full = (prefixSum0[numCell:, :] - prefixSum0[:-numCell, :]) / numCell
    trainMean[0] = trainSum0_full[: mat.shape[0], :]
    trainMean[1] = trainSum0_full[-mat.shape[0] :, :]

    # 计算维度1方向上训练单元的和
    prefixSum1 = np.zeros(shape=(mat.shape[0], mat.shape[1] + 1 + padWidth[1] * 2))
    prefixSum1[:, 1:] = np.cumsum(padded_mat[padWidth[0] : -padWidth[0], :], axis=1)
    numCell = numTrain[1]
    trainSum1_full = (prefixSum1[:, numCell:] - prefixSum1[:, :-numCell]) / numCell
    trainMean[2] = trainSum1_full[:, : mat.shape[1]]
    trainMean[3] = trainSum1_full[:, -mat.shape[1] :]

    # 取四个分支中均值最大的作为噪声水平
    noiselevel = np.min(trainMean, axis=0)

    coords = np.argwhere(mat / noiselevel > threshold)
    return coords, noiselevel
def mean_non_zero(arr):
    """计算二维数组非零元素的均值，处理空数组情况"""
    non_zero = arr[arr >= 0]
    return np.mean(non_zero) if non_zero.size > 0 else 0.0
def average_chirp_data(chirp_data):
    """对CHIRP数据进行平均"""
    if len(chirp_data) == 0:
        return []
    # 将数据转换为numpy数组以便处理
    chirp_array = np.array(chirp_data)
    chirp_array = chirp_array.reshape(-1, NUM_POINTS)  # 假设每个CHIRP有NUM_POINTS个点
    # 计算平均值
    avg_chirp = np.mean(chirp_array, axis=0)
    return avg_chirp.tolist()
def sliding_average(data, window_size):
    # 定义滑动平均函数，data为输入数据，window_size为窗口大小
    result_data = []
    # 定义结果数据列表
    sum = 0
    # 定义窗口内数据之和
    average = 0
    # 定义窗口内数据平均值
    for i in range(len(data)):
        # 遍历输入数据
        sum += data[i]
        # 将当前数据加入窗口内数据之和
        if i >= window_size:
            # 如果窗口大小大于等于窗口大小，则将最早的数据从窗口内数据之和减去
            sum -= data[i - window_size]
        # 计算窗口内数据平均值
        average = sum / (i + 1 if i < window_size else window_size)
        # 将窗口内数据平均值加入结果数据列表
        result_data.append(average)
    # 返回结果数据列表
    return result_data
# 计算每个切片的 np.max 值及其对应的频点序号和信噪比
def calculate_snr_and_max_index(chirp):

    
    # 计算chirp的最大值
    max_value = np.max(chirp)
    # 计算chirp的最大值的索引
    max_index = np.argmax(chirp)  
    # 计算chirp的平均值
    mean_value = np.mean(chirp)
    # 计算信噪比
    snr = 10 * np.log10(max_value / (mean_value + 1e-6))
    
    # 返回最大值的索引和信噪比
    return max_index, snr
def keep_column_max(arr):
    # 创建一个与原数组相同形状的零数组
    result = np.zeros_like(arr)
    # 找到每列的最大值的索引
    max_indices = np.argmax(arr, axis=0)
    # 使用高级索引将最大值保留在结果数组中
    for col_idx, row_idx in enumerate(max_indices):
        result[row_idx, col_idx] = arr[row_idx, col_idx]
    return result
def calculate_trend_slope(matrix):
    # 提取每列的非零值
    values = []
    for col in range(matrix.shape[1]):
        column = matrix[:, col]
        non_zero_values = column[column != 0]
        if len(non_zero_values) > 0:
            values.append(non_zero_values[0])
        else:
            values.append(0)  # 如果整列都是0，则添加0
    
    # 创建x轴数据点（列索引）
    x = np.arange(len(values))
    
    # 计算线性回归的斜率
    slope, _, _, _, _ = stats.linregress(x, values)
    
    return slope


# ------------------ 主程序 ------------------
if __name__ == "__main__":
    # 加载JSON数据
    load_json_data()
    if not frame_data_list:
        print("没有可用的数据，程序退出")
        exit(1)
    # 连接键盘事件
    fig.canvas.mpl_connect('key_press_event', on_key)
    # 启动动画
    ani = FuncAnimation(fig, update, init_func=init, interval=PROCESS_FRAME_RATE, blit=True, cache_frame_data=False)
    plt.show()