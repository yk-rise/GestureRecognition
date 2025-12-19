import json
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
TEST_MODE = 2  # 0: 不测试，1: 测试底噪、信噪比, 2: 测试相关性和相位差

if TEST_MODE == 1:
    JSON_FILE_PATH1 = '../Gesture_Data/Test_Data/TEST1_WuRen_1.json'  # JSON文件路径
    JSON_FILE_PATH2 = '../Gesture_Data/Test_Data/TEST1_JiaoFan_2.json'  # JSON文件路径
    JSON_FILE_PATH3 = '../Gesture_Data/Test_Data/TEST1_WuWAVE0_WuRen.json'  # JSON文件路径
    JSON_FILE_PATH4 = '../Gesture_Data/Test_Data/TEST1_WuWAVE0_JiaoFan.json'  # JSON文件路径
    # 读取两个 JSON 文件
    with open(JSON_FILE_PATH1, "r") as f:
        data1 = json.load(f)

    with open(JSON_FILE_PATH2, "r") as f:
        data2 = json.load(f)

    with open(JSON_FILE_PATH3, "r") as f:
        data3 = json.load(f)

    with open(JSON_FILE_PATH4, "r") as f:
        data4 = json.load(f)

    # 四个 key
    keys = ["mean_noise_level_ant1", "mean_noise_level_ant2", "snr_ant1", "snr_ant2"]

    # 画图
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs = axs.flatten()

    for i, key in enumerate(keys):
        y1 = data1[key]
        y2 = data2[key]
        y3 = data3[key]
        y4 = data4[key]
        x = range(len(y1))  # 假设每类数据都有100个点
        
        axs[i].plot(x, y1, label=f"{key} - WuRen", marker="o", markersize=3)
        axs[i].plot(x, y2, label=f"{key} - JiaoFan", marker="x", markersize=3)
        axs[i].plot(x, y3, label=f"{key} - WuWAVE0_WuRen", marker="^", markersize=3)
        axs[i].plot(x, y4, label=f"{key} - WuWAVE0_JiaoFan", marker="s", markersize=3)
        axs[i].set_title(f"Comparison of {key}")
        axs[i].legend()
        axs[i].grid(True)

    plt.tight_layout()
    plt.show()

if TEST_MODE == 2:
    RESULT_NUM = 128 - 1

    JSON_FILE_PATH1 = '../Gesture_Data/Test_Data/TEST2_50CM_JiaoFan_FaXian_4.json'
    with open(JSON_FILE_PATH1, "r") as f:
        data = json.load(f)
    keys = ["correlation", "theta"]
    theta = data["theta"]
    # 计算均值
    theta_mean = np.degrees(np.mean(theta))
    range_ant1_mean = np.mean(np.array(data["range_ant1"]))
    range_ant2_mean = np.mean(np.array(data["range_ant2"]))

    theta_ant1 = np.array(data["theta_ant1"])
    theta_ant2 = np.array(data["theta_ant2"])
    theta_ant1_diff = np.degrees(theta_ant1.max() - theta_ant1.min())
    theta_ant2_diff = np.degrees(theta_ant2.max() - theta_ant2.min())

    corr_values = data["correlation"]
    corr_values = np.array(corr_values).reshape(-1,RESULT_NUM)
    column_means = np.mean(corr_values, axis=0)

    # 创建一个图形
    plt.figure(figsize=(10, 6))  # 设置图形大小

    # 绘制一维数组
    plt.plot(column_means, marker='o', linestyle='-', color='b', label='两天线幅值相关性')

    # 添加标题和标签
    plt.title('两天线相关性')
    plt.xlabel('索引')
    plt.ylabel('值')
    plt.legend()  # 显示图例

    # 显示网格
    plt.grid(True)
    plt.text(0.02, 0.95, f'theta_mean: {theta_mean:.2f} °', transform=plt.gca().transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.text(0.02, 0.85, f'theta_ant1_diff: {theta_ant1_diff:.2f} °', transform=plt.gca().transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.text(0.02, 0.75, f'theta_ant2_diff: {theta_ant2_diff:.2f} °', transform=plt.gca().transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.text(0.02, 0.65, f'range_ant1_mean: {range_ant1_mean:.2f} m', transform=plt.gca().transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.text(0.02, 0.55, f'range_ant2_mean: {range_ant2_mean:.2f} m', transform=plt.gca().transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 显示图形
    plt.show()