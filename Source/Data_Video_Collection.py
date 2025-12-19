import serial
import matplotlib.pyplot as plt
import os
import datetime
import matplotlib
matplotlib.use('TkAgg')
import json
import time
import struct
import cv2
import threading
import tkinter as tk
from tkinter import messagebox


#-----------------------------配置部分-----------------------------#
NUM_CHIRPS = 64
NUM_POINTS = 19
BYTES_PER_POINT = 4
NUM_ANTS = 2

PORT = 'COM20'
BAUDRATE = 2500000

HEADER = bytes([0xBB, 0x55, 0xAA, 0x55])
FOOTER = bytes([0xDD, 0x55, 0xCC, 0x55])

FRAMES_TO_COLLECT = 1300
ACTION_WAIT_FRAME = 100

collected_frames_count = 0
frame_list = []
stop_flag = False   # 控制线程停止标志
#------------------------------------------------------------------#
import tkinter as tk
from tkinter import messagebox
import datetime
import os
import sys

def get_user_config():
    """GUI输入雷达参数和文件名配置"""
    root = tk.Tk()
    root.title("⚙️ 雷达采集配置")
    root.geometry("350x600")

    user_inputs = {}

    # ---------------- 雷达参数 ----------------
    tk.Label(root, text="📡 雷达参数配置", font=("Arial", 12, "bold")).grid(row=0, column=0, columnspan=2, pady=10)

    radar_fields = {
        "NUM_CHIRPS": "64",
        "NUM_POINTS": "19",
        "BYTES_PER_POINT": "4",
        "NUM_ANTS": "2",
        "PORT": "COM20",
        "BAUDRATE": "2500000",
        "FRAMES_TO_COLLECT": "1300",
        "ACTION_WAIT_FRAME": "100"
    }

    row = 1
    entry_widgets = {}
    for label, default in radar_fields.items():
        tk.Label(root, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=3)
        entry = tk.Entry(root)
        entry.insert(0, default)
        entry.grid(row=row, column=1, padx=10, pady=3)
        entry_widgets[label] = entry
        row += 1

    # ---------------- 文件命名 ----------------
    tk.Label(root, text="📁 文件命名配置", font=("Arial", 12, "bold")).grid(row=row, column=0, columnspan=2, pady=10)
    row += 1

    filename_fields = {
        "板号": "C19",
        "采数类型": "handl1",
        "挥手类型": "lr",
        "站位角度": "p20deg",
        "距离": "10cm",
        "帧数": "1300frm",
        "采数人姓名": "zhangwei"
    }

    filename_entries = {}
    for label, default in filename_fields.items():
        tk.Label(root, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=3)
        entry = tk.Entry(root)
        entry.insert(0, default)
        entry.grid(row=row, column=1, padx=10, pady=3)
        filename_entries[label] = entry
        row += 1

    # 生成文件名显示
    # tk.Label(root, text="生成的文件名：").grid(row=row, column=0, padx=10, pady=10, sticky="e")
    filename_var = tk.StringVar()
    filename_label = tk.Label(root, textvariable=filename_var, fg="blue", wraplength=380, justify="left")
    filename_label.grid(row=row, column=1, padx=10, pady=10)
    # row += 1

    # 保存路径显示
    # tk.Label(root, text="保存完整路径：").grid(row=row, column=0, padx=10, pady=5, sticky="e")
    path_var = tk.StringVar()
    path_label = tk.Label(root, textvariable=path_var, fg="green", wraplength=380, justify="left")
    path_label.grid(row=row, column=1, padx=10, pady=5)
    # row += 1

    def generate_filename():
        now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        parts = [
            filename_entries["板号"].get(),
            filename_entries["采数类型"].get(),
            filename_entries["挥手类型"].get(),
            filename_entries["站位角度"].get(),
            filename_entries["距离"].get(),
            filename_entries["帧数"].get(),
            filename_entries["采数人姓名"].get(),
            now
        ]
        filename = "_".join([p.strip() for p in parts if p.strip()])
        filename_var.set(filename)

        # 完整保存路径
        data_dir = '../Gesture_Data/Gesture_Data'
        full_path = os.path.join(data_dir, filename, f"{filename}.json")
        path_var.set(full_path)

    def confirm_and_start():
        generate_filename()
        if not filename_var.get():
            messagebox.showwarning("提示", "请先生成文件名！")
            return
        # 读取雷达参数
        for key, entry in entry_widgets.items():
            val = entry.get()
            if key in ["PORT"]:
                user_inputs[key] = val
            else:
                try:
                    user_inputs[key] = int(val)
                except:
                    messagebox.showerror("错误", f"{key} 必须为整数")
                    return

        # 文件名和路径
        user_inputs["filename"] = filename_var.get()
        user_inputs["full_path"] = path_var.get()
        root.destroy()

    # tk.Button(root, text="生成文件名", command=generate_filename, bg="#E0E0E0").grid(row=row, column=0, padx=10, pady=10)
    tk.Button(root, text="确认并开始采集", command=confirm_and_start, bg="#A0D468").grid(row=row, column=1, padx=10, pady=10)

    root.mainloop()
    return user_inputs

def bytes_to_decimal_little_endian(frame_index):
    return struct.unpack('<I', frame_index)[0]

def video_capture_thread(output_basename, start_event, video_ready_event):
    global stop_flag

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ 无法打开摄像头，请检查设备。")
        video_ready_event.set()
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 60:
        fps = 30.0

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"🎥 摄像头分辨率: {frame_width}x{frame_height}, FPS={fps}")

    os.makedirs(os.path.dirname(output_basename), exist_ok=True)
    out = cv2.VideoWriter(f"{output_basename}.mp4",
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps, (frame_width, frame_height))

    timestamps = []
    frame_count = 0

    print("🎬 摄像头已准备好，等待主线程启动信号...")
    video_ready_event.set()   # 通知主线程摄像头准备好了

    start_event.wait()        # 等待主线程告诉开始采集
    print("🎬 视频采集开始...")

    start_time = time.time()

    try:
        while not stop_flag:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            timestamp = round(time.time() - start_time, 3)
            out.write(frame)
            timestamps.append(timestamp)
            frame_count += 1

    finally:
        cap.release()
        out.release()

        with open(f"{output_basename}_video_timestamps.json", "w") as f:
            json.dump(timestamps, f, indent=2)
        print(f"✅ 视频保存完成: {output_basename}.mp4")
        print(f"✅ 时间戳保存完成: {output_basename}_video_timestamps.json")
        print(f"🎥 视频结束，共录制 {frame_count} 帧")

# ---------------- 主函数 ---------------- #
def main():
    global collected_frames_count, frame_list, stop_flag
    output_filename = OUTPUT_FILENAME
    output_basename = output_filename.replace('.json', '')

    # --- 两个同步事件 ---
    start_event = threading.Event()        # 视频/雷达同步开始
    video_ready_event = threading.Event()  # 视频初始化完成

    # 启动视频线程
    video_thread = threading.Thread(
        target=video_capture_thread,
        args=(output_basename, start_event, video_ready_event)
    )
    video_thread.start()

    # 等待视频线程初始化完毕
    print("⏳ 等待摄像头初始化...")
    video_ready_event.wait()
    print("🎬 摄像头初始化完成")

    # 打开串口
    ser = serial.Serial(PORT, BAUDRATE, timeout=0.1)
    buffer = bytearray()
    print(f"📡 开始监听串口 {PORT}...")

    # --- 正式同步：视频与雷达同时开始 ---
    start_time = time.time()
    start_event.set()
    print("⏱️ 开始采集")

    radar_timestamps = []

    try:
        while True:

            if ser.in_waiting > 0:
                buffer.extend(ser.read(ser.in_waiting))

            header_pos = buffer.find(HEADER)
            if header_pos >= 0:
                remaining = buffer[header_pos + len(HEADER):]
                footer_pos = remaining.find(FOOTER)

                if footer_pos >= 0:
                    ticks = int.from_bytes(remaining[0:3], byteorder='little')
                    frame = remaining[20:footer_pos]

                    expected_len = NUM_POINTS * BYTES_PER_POINT * NUM_CHIRPS * NUM_ANTS

                    if len(frame) == expected_len:
                        if collected_frames_count < FRAMES_TO_COLLECT:

                            if collected_frames_count == 0:
                                radar_start_tick = ticks

                            timestamp = (ticks - radar_start_tick) / 1000
                            radar_timestamps.append(timestamp)

                            frame_dict = {
                                "frame_id": collected_frames_count,
                                "timestamp": timestamp,
                                "frame_data": list(frame),
                            }
                            frame_list.append(frame_dict)

                            print(f"📡 {collected_frames_count}/{FRAMES_TO_COLLECT}")

                            collected_frames_count += 1
                        else:
                            print("📡 雷达采集完成！")
                            stop_flag = True
                            break

                    buffer = remaining[footer_pos + len(FOOTER):]

    finally:
        ser.close()
        video_thread.join()

        os.makedirs(os.path.dirname(output_filename), exist_ok=True)

        with open(output_filename, 'w') as f:
            json.dump(frame_list, f)

        with open(f"{output_basename}_radar_timestamps.json", 'w') as f:
            json.dump(radar_timestamps, f, indent=2)

        print("✅ 数据已保存")


        print(f"✅ 数据保存完成: {output_filename}")
        print(f"✅ 雷达时间戳保存完成: {output_basename}_radar_timestamps.json")
        print(f"✅ 同步索引文件: {output_basename}_sync_index.json")


if __name__ == "__main__":
    config = get_user_config()

    NUM_CHIRPS = config["NUM_CHIRPS"]
    NUM_POINTS = config["NUM_POINTS"]
    BYTES_PER_POINT = config["BYTES_PER_POINT"]
    NUM_ANTS = config["NUM_ANTS"]
    PORT = config["PORT"]
    BAUDRATE = config["BAUDRATE"]
    FRAMES_TO_COLLECT = config["FRAMES_TO_COLLECT"]
    ACTION_WAIT_FRAME = config["ACTION_WAIT_FRAME"]
    OUTPUT_FILENAME = config["full_path"]

    main()
