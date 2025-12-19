# 手势识别算法库

## 项目结构

```
gesture_recognition
├── Source
│   ├── Data_Collection.py # 数据收集脚本（采集ADC数据）
│   ├── Data_Collection_1dfft.py # 数据收集脚本（采集1D FFT数据）
│   ├── Data_Video_Collection.py # 数据收集脚本（采集视频和1DFFT数据以及时间戳数据）
│   ├── Gesture_label.py # 手势标签脚本（手动复核标签）
│   ├── Gesture_offline_1dfft.py # 离线手势识别脚本（1D FFT）
│   ├── Gesture_offline.py # 离线手势识别脚本（ADC）
│   ├── get_feature.m # MATLAB脚本（输入原始特征，获取衍生特征）
│   ├── SVM.py # SVM分类器
│   └── Test_Draw.py # 一些测试的集合函数
│ 
├── Project
│   ├── RC2412FR_EXTMCU-capture.rar # 采集1DFFT数据工程
│   └── RC2412FR_EXTMCU-data.zip # 采集ADC数据工程
└── 
```

