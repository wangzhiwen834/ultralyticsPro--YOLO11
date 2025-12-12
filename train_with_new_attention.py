"""
使用新的 Attention 机制训练 YOLO11
- 广播机制
- Sigmoid 注意力
- 零上采样
"""

import sys
import argparse
import os
from datetime import datetime

from ultralytics import YOLO

def main(opt):
    """训练主函数"""
    
    print("=" * 70)
    print("YOLO11 训练 - 使用改进的 C2PSA Attention 模块")
    print("=" * 70)
    print(f"配置文件: {opt.cfg}")
    print(f"数据集: {opt.data}")
    print(f"训练轮数: {opt.epochs}")
    print(f"图像大小: {opt.imgsz}")
    print(f"批次大小: {opt.batch}")
    print(f"设备: {opt.device}")
    print("=" * 70)
    
    # 加载模型
    print("\n[1/3] 加载模型配置...")
    model = YOLO(opt.cfg)
    
    # 显示模型信息
    print("\n[2/3] 模型信息:")
    model.info()
    
    # 开始训练
    print("\n[3/3] 开始训练...")
    print("-" * 70)
    
    # 生成实验名称
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"yolo11_new_attention_{timestamp}"
    
    results = model.train(
        data=opt.data,
        epochs=opt.epochs,
        imgsz=opt.imgsz,
        batch=opt.batch,
        device=opt.device,
        # 训练配置
        patience=50,              # 早停耐心值
        save=True,                # 保存检查点
        save_period=10,           # 每10轮保存一次
        cache=False,              # 不缓存图像（节省内存）
        # 优化器配置
        optimizer='AdamW',        # 使用 AdamW 优化器
        lr0=0.001,               # 初始学习率
        lrf=0.01,                # 最终学习率因子
        momentum=0.937,          # SGD momentum
        weight_decay=0.0005,     # 权重衰减
        warmup_epochs=3,         # 预热轮数
        warmup_momentum=0.8,     # 预热动量
        # 数据增强
        hsv_h=0.015,             # HSV色调增强
        hsv_s=0.7,               # HSV饱和度增强
        hsv_v=0.4,               # HSV明度增强
        degrees=0.0,             # 旋转角度
        translate=0.1,           # 平移
        scale=0.5,               # 缩放
        shear=0.0,               # 剪切
        perspective=0.0,         # 透视
        flipud=0.0,              # 上下翻转
        fliplr=0.5,              # 左右翻转
        mosaic=1.0,              # mosaic增强
        mixup=0.0,               # mixup增强
        copy_paste=0.0,          # copy-paste增强
        # 输出配置
        project=opt.project,     # 项目路径
        name=experiment_name,    # 实验名称
        exist_ok=True,           # 允许覆盖
        pretrained=False,        # 不使用预训练权重
        verbose=True,            # 详细输出
        seed=0,                  # 随机种子
        deterministic=True,      # 确定性训练
        single_cls=False,        # 不是单类别
        rect=False,              # 不使用矩形训练
        cos_lr=True,             # 使用余弦学习率
        close_mosaic=10,         # 最后10轮关闭mosaic
        amp=True,                # 自动混合精度
        fraction=1.0,            # 使用100%的数据
        profile=False,           # 不进行性能分析
        freeze=None,             # 不冻结层
        # 验证配置
        val=True,                # 启用验证
        plots=True,              # 生成图表
    )
    
    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print(f"最佳模型保存在: {model.trainer.best}")
    print(f"最后模型保存在: {model.trainer.last}")
    print(f"结果保存在: {model.trainer.save_dir}")
    print("=" * 70)
    
    return results

def parse_opt(known=False):
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO11 训练 - 改进的 Attention 机制')
    
    # 模型配置
    parser.add_argument('--cfg', type=str, 
                        default='ultralytics/cfg_yolo11/原始/yolo11.yaml',
                        help='模型配置文件路径')
    
    # 数据集配置
    parser.add_argument('--data', type=str,
                        default='C:/Users/11422/Desktop/paper/数据集/A_草霉和叶片病虫害_目标检测_YOLO格式/A_草霉和叶片病虫害_目标检测_YOLO格式/dataset.yaml',
                        help='数据集配置文件路径')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像大小')
    parser.add_argument('--batch', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备 (0, 1, 2, ... 或 cpu)')
    
    # 输出配置
    parser.add_argument('--project', type=str, default='runs/train',
                        help='项目保存路径')
    
    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)

