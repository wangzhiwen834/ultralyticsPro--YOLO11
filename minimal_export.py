import os
import sys

# 首先检查环境
print(f"Python版本: {sys.version}")
print(f"当前目录: {os.getcwd()}")

# 模型路径
model_path = r'C:\Users\11422\Desktop\paper\ultralyticsPro--YOLO11\runs\train\v11n100student\weights\best.pt'

# 检查模型文件是否存在
if not os.path.exists(model_path):
    print(f"错误：找不到模型文件 {model_path}")
    exit(1)

print(f"模型文件存在: {model_path}")
print("文件大小: {:.2f} MB".format(os.path.getsize(model_path) / (1024 * 1024)))

# 尝试使用yolo命令行工具
print("\n尝试使用yolo命令行导出...")
try:
    # 创建一个临时批处理文件来执行导出
    batch_content = '''
python -c "
import sys
sys.modules['matplotlib'] = type('DummyMatplotlib', (), {'__getattr__': lambda *args, **kwargs: type('DummyModule', (), {'__getattr__': lambda *args, **kwargs: None})})
sys.modules['matplotlib.pyplot'] = sys.modules['matplotlib']
from ultralytics import YOLO
model = YOLO(r'C:\\Users\\11422\\Desktop\\paper\\ultralyticsPro--YOLO11\\runs\\train\\v11n100student\\weights\\best.pt')
try:
    onnx_path = model.export(format='onnx', simplify=True, imgsz=640)
    print(f'ONNX导出成功: {onnx_path}')
except Exception as e:
    print(f'导出过程出错: {e}')
"
'''
    
    with open('export_temp.bat', 'w', encoding='utf-8') as f:
        f.write(batch_content)
    
    print("执行批处理文件...")
    os.system('export_temp.bat')
    print("批处理执行完成")
    
    # 检查是否生成了ONNX文件
    print("\n检查是否生成了ONNX文件:")
    for file in os.listdir('.'):
        if file.endswith('.onnx'):
            print(f"找到ONNX文件: {file}")
            print(f"文件大小: {os.path.getsize(file) / (1024 * 1024):.2f} MB")
except Exception as e:
    print(f"命令行导出失败: {e}")

print("\n导出过程完成")