import warnings
import os

# 设置环境变量解决OpenMP冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 使用自定义的YOLOv5n模型配置文件，已将类别数量修改为8类以匹配学生行为数据集
    model = YOLO('ultralytics/cfg/models/v5/yolov5n_student.yaml', task='detect')
    # 训练模型，使用studentdataset数据集
    model.train(data='c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/studentdataset/dataset.yaml',
                task='detect',
                cache=False,
                imgsz=640,
                epochs=100,  # 训练轮数修改为100
                single_cls=False,  # 是否是单类别检测
                batch=8,  # 批次大小，减小以避免内存问题
                close_mosaic=0,
                device='0',
                optimizer='AdamW', # 使用AdamW优化器代替SGD
                lr0=0.001,  # 设置初始学习率
                amp=True,  # 自动混合精度训练
                project='runs/train',
                augment=True,  # 启用数据增强
                degrees=10.0,  # 旋转角度增强
                translate=0.2,  # 平移增强
                scale=0.5,  # 缩放增强
                shear=0.0,  # 剪切增强
                mosaic=1.0,  # 马赛克增强
                hsv_h=0.015,  # 色调增强
                hsv_s=0.7,  # 饱和度增强
                hsv_v=0.4,  # 明度增强
                name='YOLO11n-student-100epochs'  # 使用YOLO11n模型在studentdataset上的保存名称
                )

