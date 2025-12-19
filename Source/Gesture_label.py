
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False  

import matplotlib.colors as mcolors
from matplotlib.widgets import Button
import numpy as np
import cv2
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox

# ----------------- GUI 参数设置 -----------------
def launch_gui(run_callback):
    root = tk.Tk()
    root.title("参数设置 - Radar Labeling Tool")
    root.geometry("520x260")

    tk.Label(root, text="文件路径:").pack(anchor="w", padx=10, pady=5)
    base_path_var = tk.StringVar()
    tk.Entry(root, textvariable=base_path_var, width=55).pack(padx=10)

    tk.Label(root, text="文件名:").pack(anchor="w", padx=10, pady=5)
    file_prefix_var = tk.StringVar()
    tk.Entry(root, textvariable=file_prefix_var, width=55).pack(padx=10)

    def choose_file_and_extract():
        file_path = filedialog.askopenfilename(title="选择任意数据文件")
        if not file_path:
            return
        base_dir = os.path.dirname(file_path)
        file_name = os.path.basename(file_path)
        file_prefix = os.path.splitext(file_name)[0]
        base_path_var.set(base_dir)
        file_prefix_var.set(file_prefix)
        print("从文件自动解析：", base_dir, file_prefix)

    tk.Button(root, text="从文件自动解析 文件路径和文件名",
              command=choose_file_and_extract, bg="#e6f7ff").pack(pady=5)

    def on_run():
        base_path = base_path_var.get().strip()
        file_prefix = file_prefix_var.get().strip()
        if not base_path or not file_prefix:
            messagebox.showerror("错误", "路径或文件名不能为空！")
            return
        root.destroy()
        run_callback(base_path, file_prefix)

    tk.Button(root, text="运行程序", command=on_run, bg="lightblue").pack(pady=15)
    root.mainloop()

# ----------------- 交互标注工具 -----------------
def interactive_labeling_with_video(data_list, radar_ts_path, video_path, video_ts_path,
                                    window_size=1, view_width=100, step_size=None, page_step=100):
    if step_size is None:
        step_size = max(1, window_size // 2)

    pic_num = len(data_list) - 1
    data_length = len(data_list[0])

    existing_labels = np.array(data_list[4], dtype=int)
    existing_labels = existing_labels[:max(0, data_length - window_size + 1)]
    labels = np.zeros(max(0, data_length - window_size + 1), dtype=int)
    labels[:len(existing_labels)] = existing_labels
    labels = labels + 2  # 内部偏移

    current_pic = 0
    start_idx = 0
    current_label = None
    view_start = 0
    view_end = min(view_width, data_length)

    color_map = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"❌ 无法打开视频 {video_path}")

    with open(video_ts_path, 'r') as f:
        video_timestamps = np.array(json.load(f), dtype=float)
    with open(radar_ts_path, 'r') as f:
        radar_timestamps = np.array(json.load(f), dtype=float)
    time_diff = video_timestamps[0] - radar_timestamps[0]
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎥 视频帧 {n_frames}, 雷达帧 {len(radar_timestamps)}")

    mouse_select_start = None
    mouse_select_end = None
    selected_range = None  
    play_flag = True  

    plt.ion()
    fig, (ax_signal, ax_video) = plt.subplots(1, 2, figsize=(14, 6))
    # 添加操作说明文本框
    help_text = """操作说明：
    ← → : 左右移动
    A/D : 快速移动
    1-9 : 标注标签
    ↑/↓ : 切换信号
    E : 显示标签
    Q : 退出程序
    鼠标拖选 : 选择区域"""
    fig.text(0.87, 0.15, help_text, fontsize=10, 
            bbox=dict(facecolor='white', alpha=0.8), 
            verticalalignment='center')

    fig.canvas.manager.set_window_title("Interactive Labeling + Video")
    fig.subplots_adjust(right=0.85, top=0.88)

    # 标签按钮
    ax_btn1 = plt.axes([0.01, 0.72, 0.09, 0.08])
    ax_btn2 = plt.axes([0.01, 0.59, 0.09, 0.08])
    ax_btn3 = plt.axes([0.01, 0.46, 0.09, 0.08])
    btn1 = Button(ax_btn1, '左挥手')
    btn2 = Button(ax_btn2, '无动作')
    btn3 = Button(ax_btn3, '右挥手')

    # 页按钮
    ax_prev_page = plt.axes([0.13, 0.02, 0.12, 0.045])
    ax_next_page = plt.axes([0.33, 0.02, 0.12, 0.045])
    btn_prev_page = Button(ax_prev_page, '上一页')
    btn_next_page = Button(ax_next_page, '下一页')

    # 取消播放按钮
    ax_cancel = plt.axes([0.01, 0.33, 0.09, 0.08])
    btn_cancel = Button(ax_cancel, '取消播放')

    def get_frame_by_time(target_time):
        if len(video_timestamps) == 0 or n_frames == 0:
            return np.zeros((480, 640, 3), dtype=np.uint8), 0
        tmap = target_time + time_diff
        idx = int(np.argmin(np.abs(video_timestamps - tmap)))
        idx = np.clip(idx, 0, n_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            return np.zeros((480, 640, 3), dtype=np.uint8), idx
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), idx

    def play_selected_video():
        nonlocal selected_range, play_flag
        if selected_range is None:
            return
        play_flag = True
        left, right = selected_range
        left = max(0, min(left, len(radar_timestamps)-1))
        right = max(0, min(right, len(radar_timestamps)-1))

        print(f"▶ 播放选区视频：雷达帧 {left} → {right}")

        for ridx in range(left, right + 1):
            if not play_flag:
                print("⏹ 视频播放被取消")
                break
            radar_time = float(radar_timestamps[ridx])
            frame_rgb, vid_idx = get_frame_by_time(radar_time)
            ax_video.clear()
            ax_video.imshow(frame_rgb)
            ax_video.axis('off')
            ax_video.set_title(f"Video (Playing) | radar_t={radar_time:.3f}s | frame={vid_idx}")
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            dt = radar_timestamps[ridx+1]-radar_timestamps[ridx] if ridx<len(radar_timestamps)-1 else 0.03
            plt.pause(max(0.005, min(dt, 0.2)))
        update_display()

    def stop_play():
        nonlocal play_flag
        play_flag = False

    btn1.on_clicked(lambda event: apply_label(1))
    btn2.on_clicked(lambda event: apply_label(2))
    btn3.on_clicked(lambda event: apply_label(3))
    btn_cancel.on_clicked(lambda event: stop_play())
    btn_prev_page.on_clicked(lambda event: jump_page(-page_step))
    btn_next_page.on_clicked(lambda event: jump_page(page_step))

    def update_display():
        nonlocal mouse_select_start, mouse_select_end, selected_range, view_start, view_end
        ax_signal.clear()
        signal = np.array(data_list[current_pic])
        v_start = max(0, min(view_start, len(signal)-1))
        v_end = min(view_end, len(signal))
        signal_view = signal[v_start:v_end]
        ax_signal.plot(np.arange(v_start, v_end), signal_view, lw=1)
        ax_signal.axvspan(start_idx, start_idx+window_size, color='orange', alpha=0.5)
        for i, lab in enumerate(labels):
            if lab != 0:
                color = color_map[(lab-1)%len(color_map)]
                ax_signal.axvspan(i, i+window_size, color=color, alpha=0.12)
        if mouse_select_start is not None and mouse_select_end is not None:
            ax_signal.axvspan(min(mouse_select_start,mouse_select_end),
                              max(mouse_select_start,mouse_select_end)+1,
                              color='yellow', alpha=0.3)
        if selected_range is not None:
            left, right = selected_range
            ax_signal.axvspan(left, right+1, color='red', alpha=0.15)
        ax_signal.set_title(f"Signal {current_pic+1}/{pic_num} | start_idx={start_idx}")
        ax_signal.set_xlim(v_start, v_end)
        ax_signal.set_ylim(np.min(signal), np.max(signal))
        r_idx = min(start_idx, len(radar_timestamps)-1)
        radar_time = float(radar_timestamps[r_idx])
        frame_rgb, vid_idx = get_frame_by_time(radar_time)
        ax_video.clear()
        ax_video.imshow(frame_rgb)
        ax_video.axis('off')
        ax_video.set_title(f"Video | radar_t={radar_time:.3f}s | frame={vid_idx}")
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    def apply_label(num):
        nonlocal selected_range, labels, start_idx
        internal_val = int(num)
        if selected_range is not None:
            left, right = selected_range
            labels[left:right+1] = internal_val
            print(f"[按钮] 批量标注区间 {left}-{right} 为 {num}")
        else:
            labels[start_idx] = internal_val
            print(f"[按钮] 单点标注 idx={start_idx} 为 {num}")
        update_display()

    def jump_page(delta):
        nonlocal start_idx, view_start, view_end
        new_idx = start_idx + delta
        start_idx = max(0, min(new_idx, data_length-1))
        if start_idx < view_start:
            view_start = max(0, start_idx)
            view_end = view_start + view_width
        elif start_idx > view_end:
            view_end = min(data_length, start_idx + 1)
            view_start = max(0, view_end - view_width)
        update_display()

    def on_key(event):
        nonlocal start_idx, current_label, current_pic, view_start, view_end, selected_range
        if event.key in ['right']:
            start_idx = min(start_idx + step_size, data_length-1)
        elif event.key in ['left']:
            start_idx = max(start_idx - step_size, 0)
        elif event.key in ['d']:
            start_idx = min(start_idx + 10*step_size, data_length-1)
        elif event.key in ['a']:
            start_idx = max(start_idx - 10*step_size, 0)
        elif event.key in '123456789':
            current_label = int(event.key)
            if selected_range is not None:
                left, right = selected_range
                labels[left:right+1] = current_label
            else:
                labels[start_idx] = current_label
        elif event.key == 'up':
            current_pic = (current_pic + 1) % pic_num
        elif event.key == 'down':
            current_pic = (current_pic - 1) % pic_num
        elif event.key == 'e':
            print(labels)
        elif event.key == 'q':
            plt.close(fig)
            return
        update_display()

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('button_press_event', lambda e: mouse_press(e))
    fig.canvas.mpl_connect('motion_notify_event', lambda e: mouse_move(e))
    fig.canvas.mpl_connect('button_release_event', lambda e: mouse_release(e))

    def mouse_press(event):
        nonlocal start_idx,mouse_select_start, mouse_select_end, selected_range
        if event.inaxes != ax_signal or event.xdata is None:
            return
        mouse_select_start = int(round(event.xdata))
        start_idx = mouse_select_start
        mouse_select_end = None
        selected_range = None
        update_display()

    def mouse_move(event):
        nonlocal mouse_select_end
        if mouse_select_start is None or event.inaxes != ax_signal or event.xdata is None:
            return
        mouse_select_end = int(round(event.xdata))
        update_display()

    def mouse_release(event):
        nonlocal mouse_select_start, mouse_select_end, selected_range
        if mouse_select_start is None or event.xdata is None:
            mouse_select_start = mouse_select_end = None
            return
        mouse_select_end = int(round(event.xdata))
        left = max(0, min(mouse_select_start, mouse_select_end))
        right = min(len(labels)-1, max(mouse_select_start, mouse_select_end))
        selected_range = (left, right)
        mouse_select_start = mouse_select_end = None
        update_display()
        play_selected_video()

    update_display()
    plt.show(block=True)
    cap.release()
    return labels

# ----------------- 主程序入口 -----------------
if __name__ == '__main__':
    def run_with_params(BASE_PATH, FILE_PREFIX):
        VIDEO_FILE_PATH = f'{BASE_PATH}/{FILE_PREFIX}.mp4'
        VIDEO_TS_PATH = f'{BASE_PATH}/{FILE_PREFIX}_video_timestamps.json'
        RADAR_TS_PATH = f'{BASE_PATH}/{FILE_PREFIX}_radar_timestamps.json'
        DATA_PATH = f'{BASE_PATH}/feature_data/{FILE_PREFIX}_rvap.csv'
        LABEL_PATH = f'{BASE_PATH}/{FILE_PREFIX}_labels.csv'

        data_array = np.loadtxt(DATA_PATH, delimiter=',')
        data_list = data_array.tolist()

        labels = interactive_labeling_with_video(
            data_list,
            radar_ts_path=RADAR_TS_PATH,
            video_path=VIDEO_FILE_PATH,
            video_ts_path=VIDEO_TS_PATH,
            window_size=1,
            view_width=100,
            step_size=1
        )
        labels = labels - 2
        labels = labels.T
        np.savetxt(LABEL_PATH, labels, delimiter=',', fmt='%d')
        data_list[4] = labels.tolist()
        new_data_array = np.array(data_list, dtype=float)

        np.savetxt(DATA_PATH, new_data_array, delimiter=',', fmt='%.6f')
    launch_gui(run_with_params)
