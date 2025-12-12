@echo off
echo ===================================================================
echo YOLO11 训练 - 新的 Attention 机制（数据集路径已更正）
echo ===================================================================
echo.
echo 配置信息:
echo - 模型: YOLO11n (使用改进的 C2PSA Attention + Sigmoid)
echo - 数据集: 草莓和叶片病虫害检测 (7 个类别)
echo - 数据集路径: C:\Users\11422\Desktop\paper\数据集\...
echo - 训练轮数: 150
echo - 批次大小: 2
echo - 图像大小: 640x640
echo ===================================================================
echo.
echo 开始训练...
echo.

cd /d C:\Users\11422\Desktop\paper\ultralyticsPro--YOLO11
python train_with_new_attention.py

echo.
echo ===================================================================
echo 训练完成或已退出！
echo ===================================================================
echo.
pause


