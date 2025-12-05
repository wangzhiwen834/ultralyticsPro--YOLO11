import sys
import argparse
import os

# https://www.codewithgpu.com/u/iscyy

# sys.path.append('/root/ultralyticsPro/') # Path 以Autodl为例

from ultralytics import YOLO

def main(opt):
    yaml = opt.cfg 
    model = YOLO(yaml) # 直接加载yaml文件训练
    # model = YOLO(weights)  # 直接加载权重文件进行训练
    # model = YOLO(yaml).load(weights) # 加载yaml配置文件的同时，加载权重进行训练

    model.info()

    results = model.train(data='c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/data112/yolo_data/A_草霉和叶片病虫害_目标检测_YOLO格式/dataset.yaml',  # 训练参数均可以重新设置
                        epochs=150, 
                        imgsz=640, 
                        batch=2,    
                        device=0  
                        )

def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/ultralytics/cfg_yolo11/原始/yolo11.yaml', help='initial weights path')
    parser.add_argument('--weights', type=str, default='', help='')

    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)