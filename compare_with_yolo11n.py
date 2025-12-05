import torch
from ultralytics import YOLO
import os
import numpy as np

def count_parameters(model):
    """
    计算模型的总参数量和可训练参数量
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def params_to_mb(params):
    """
    将参数量转换为MB
    """
    # 每个参数通常是4字节（float32）
    return params * 4 / (1024 * 1024)

def main():
    print("开始比较 YOLO11-C2f-RepNCSPFPN-XIoU-LADH-QFocalLoss 与 YOLO11n 原始模型的参数量...\n")
    
    try:
        # 加载改进模型
        improved_model_path = "c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/ultralytics/cfg_yolo11/YOLO11-多个创新点组合改进/YOLO11-C2f-RepNCSPFPN-XIoU-LADH-QFocalLoss.yaml"
        if os.path.exists(improved_model_path):
            improved_model = YOLO(improved_model_path, verbose=False)
            improved_total, improved_trainable = count_parameters(improved_model.model)
            improved_mb = params_to_mb(improved_total)
            print(f"改进模型 (YOLO11-C2f-RepNCSPFPN-XIoU-LADH-QFocalLoss):")
            print(f"  总参数量: {improved_total:,}")
            print(f"  可训练参数量: {improved_trainable:,}")
            print(f"  模型大小: {improved_mb:.2f} MB\n")
        else:
            print(f"错误: 找不到改进模型配置文件: {improved_model_path}")
            improved_total = None
        
        # 加载原始YOLO11n模型
        # 尝试加载nano尺度模型（从配置或预训练权重）
        # 首先尝试直接从配置文件加载
        yolo11n_path = "c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/ultralytics/cfg_yolo11/YOLO11/yolo11n.yaml"
        if os.path.exists(yolo11n_path):
            original_model = YOLO(yolo11n_path, verbose=False)
            original_total, original_trainable = count_parameters(original_model.model)
            original_mb = params_to_mb(original_total)
        # 如果配置文件不存在，尝试使用预训练权重
        elif os.path.exists("c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/yolo11n.pt"):
            original_model = YOLO("c:/Users/11422/Desktop/paper/ultralyticsPro--YOLO11/yolo11n.pt", verbose=False)
            original_total, original_trainable = count_parameters(original_model.model)
            original_mb = params_to_mb(original_total)
        else:
            print("错误: 找不到YOLO11n模型配置文件或预训练权重")
            original_total = None
        
        if original_total is not None:
            print(f"原始模型 (YOLO11n):")
            print(f"  总参数量: {original_total:,}")
            print(f"  可训练参数量: {original_trainable:,}")
            print(f"  模型大小: {original_mb:.2f} MB\n")
        
        # 计算差异
        if improved_total is not None and original_total is not None:
            diff_params = improved_total - original_total
            diff_percent = (diff_params / original_total) * 100
            diff_mb = params_to_mb(diff_params)
            
            print("参数量比较结果:")
            print(f"  差异参数量: {diff_params:,}")
            print(f"  差异百分比: {diff_percent:.2f}%")
            print(f"  差异大小: {diff_mb:.2f} MB")
            print(f"  结论: 改进模型比原始模型{'多' if diff_params > 0 else '少'}了{abs(diff_percent):.2f}%的参数量")
            
            # 分析差异原因
            print("\n可能的差异原因:")
            if diff_params > 0:
                print("  1. RepNCSPELAN4模块可能增加了额外的卷积层")
                print("  2. LADH检测头相比原始检测头结构更复杂")
                print("  3. C2f模块相比原始的C3模块可能参数略有增加")
            else:
                print("  1. 改进模型可能通过优化减少了冗余参数")
                print("  2. LADH设计可能比原始检测头更轻量")
        
    except Exception as e:
        print(f"比较过程中出现错误: {e}")

if __name__ == "__main__":
    main()