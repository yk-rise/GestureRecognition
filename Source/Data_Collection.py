import serial
import matplotlib.pyplot as plt
import os
from datetime import datetime
# 使用专门的GUI后端
# 在代码顶部添加
import matplotlib
matplotlib.use('TkAgg')  # 明确指定GUI后端
import json
from scipy import stats
import numpy as np
import sys
import time
import struct
#-----------------------------配置条项-----------------------------#
#----------------------------------------------------#
#----------------------------------------------------#
#----------------------------------------------------#
# 时域接收配置
NUM_CHIRPS = 64 # 时域信号模式下的CHIRP数
NUM_POINTS = 128  # 时域信号模式下的频点数
BYTES_PER_POINT = 1  # 每个频点的字节数
NUM_ANTS = 2  # 天线数
#----------------------------------------------------#
# 串口配置
PORT = 'COM9'
# PORT = 'COM29'
BAUDRATE = 2000000

# 帧结构配置 (大端序)
HEADER = bytes([0xBB] + [0x55] + [0xAA] + [0x55])  # 
FOOTER = bytes([0xDD] + [0x55] + [0xCC] + [0x55])  # 
# 采集配置
FRAMES_TO_COLLECT = 1000  # 目标采集帧数
ACTION_WAIT_FRAME = 20  # 动作准备帧数
# 用于存储解析后的帧数据，列表中的每个元素是一帧（一个字典）
collected_frames_count = 0
frame_list = []

def get_valid_filename():
    """获取有效的文件名"""
    data_dir = '../Gesture_Data/Gesture_Data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    while True:
        filename = input("看到字符串“---------------动作开始---------------”后开始动作。\n注意：挥手切换方向时，中间停顿1~2s。\n（命名规则：硬件编号(A10:批次为A的10号板子)_动作名称(hand1:挥手动作1)_动作信息(rl:初次挥手从右到左， 再从左到右)_目标距离雷达距离(30cm:表示距离30cm)_帧数(100frm:表示100帧)_人员名称(姓名全拼小写)\n例子：B1_hand1_rl_30cm_100frm_qiyikang\n请输入要保存的文件名：")
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        full_path = os.path.join(data_dir, f"{filename}_{current_time}.json")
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

def bytes_to_decimal_little_endian(frame_index):
    # 使用'<I'格式，其中：
    # '<' 表示小端序
    # 'I' 表示无符号4字节整数
    return struct.unpack('<I', frame_index)[0]


def main():
    global collected_frames_count, frame_list, ser, buffer
    # 获取保存文件名
    output_filename = get_valid_filename()
    start_time = time.time()
    # 初始化串口
    ser = serial.Serial(PORT, BAUDRATE, timeout=0.1)
    buffer = bytearray()
    print(f"开始监听串口 {PORT}...")

    try:
        while True:
            # 读取数据
            if ser.in_waiting > 0:
                buffer.extend(ser.read(ser.in_waiting))
            plt.pause(0.001)
            # 查找帧头
            header_pos = buffer.find(HEADER)
            if header_pos >= 0:
                remaining = buffer[header_pos + len(HEADER):]
                
                # 查找帧尾
                footer_pos = remaining.find(FOOTER)
                if footer_pos >= 0:
                    frame_index = remaining[0:3]
                    curr_pack = remaining[4:5]
                    total_pack = remaining[6:7]
                    data_type = remaining[8]
                    samp_ants = remaining[9]
                    data_crc16 = remaining[10:11]
                    samp_intv = remaining[12:13]
                    data_bytes = remaining[14:15]
                    samp_points = remaining[16:17]
                    samp_chirps = remaining[18:19]
                    frame = remaining[20:footer_pos]
                    
                    if len(frame) == NUM_POINTS * BYTES_PER_POINT * NUM_CHIRPS * NUM_ANTS:  # 确保帧长度正确
                        if collected_frames_count < FRAMES_TO_COLLECT:
                            frame_data_list = list(frame)
                            result = int.from_bytes(frame_index, byteorder='little')
                            print(f"index::{result}")
                            frame_dict = {
                                "frame_id": collected_frames_count,
                                "frame_data": frame_data_list,
                            }
                            frame_list.append(frame_dict)
                            print(f"已收集帧数：{collected_frames_count + 1}/{FRAMES_TO_COLLECT}")
                            if collected_frames_count == ACTION_WAIT_FRAME:
                                print("---------------动作开始---------------")
                            collected_frames_count += 1
                        else:
                            end_time = time.time()
                            execution_time = end_time - start_time
                            print(f"代码执行时间: {execution_time} 秒")
                            print("已收集足够帧数，停止收集")
                            # 保存数据到JSON文件
                            with open(output_filename, 'w') as f:
                                json.dump(frame_list, f)
                            print(f"数据已保存到 {output_filename}")
                            sys.exit(0)
                    # 移除已处理的数据
                    buffer = remaining[footer_pos + len(FOOTER):]
            
            # 防止缓冲区膨胀
            if len(buffer) > 1024*1024*16:
                buffer.clear()

    except KeyboardInterrupt:
        print("\n程序终止")
    finally:
        
        ser.close()
        plt.close()

if __name__ == "__main__":
    main()
