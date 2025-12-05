#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX模型转换为K230 kmodel格式的脚本
"""

import os
import sys
import nncase
import numpy as np
import argparse

def onnx_to_kmodel(onnx_path, kmodel_path, input_shape=(1, 3, 640, 640)):
    """
    将ONNX模型转换为K230 kmodel格式
    
    Args:
        onnx_path: ONNX模型路径
        kmodel_path: 输出kmodel路径
        input_shape: 模型输入形状
    """
    print(f"开始转换: {onnx_path} -> {kmodel_path}")
    print(f"输入形状: {input_shape}")
    
    # 检查模型文件是否存在
    if not os.path.exists(onnx_path):
        print(f"错误: 找不到ONNX模型文件 {onnx_path}")
        return False
    
    try:
        # 创建编译选项
        compile_options = nncase.CompileOptions()
        compile_options.target = 'k230'
        compile_options.dump_ir = True
        compile_options.dump_asm = True
        compile_options.dump_dir = 'nncase_dump'
        
        # 创建输入配置
        import_options = nncase.ImportOptions()
        
        # 创建NNCase编译器
        compiler = nncase.Compiler(compile_options)
        
        # 导入ONNX模型
        print("正在导入ONNX模型...")
        compiler.import_onnx(onnx_path, import_options)
        
        # 设置输入形状
        print(f"设置输入形状: {input_shape}")
        input_shape_config = compiler.model_config.inputs['images']
        input_shape_config.shape = list(input_shape)
        
        # 编译模型
        print("开始编译模型...")
        compiler.compile()
        
        # 保存kmodel文件
        print(f"正在保存kmodel文件: {kmodel_path}")
        compiler.gencode_to_file(kmodel_path)
        
        print("转换成功！")
        return True
        
    except Exception as e:
        print(f"转换过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='将ONNX模型转换为K230 kmodel格式')
    parser.add_argument('--onnx', type=str, default=r'C:\Users\11422\Desktop\paper\ultralyticsPro--YOLO11\runs\train\v11n100student\weights\best.onnx',
                        help='ONNX模型路径')
    parser.add_argument('--output', type=str, default='best.kmodel',
                        help='输出kmodel路径')
    parser.add_argument('--width', type=int, default=640,
                        help='输入图像宽度')
    parser.add_argument('--height', type=int, default=640,
                        help='输入图像高度')
    
    args = parser.parse_args()
    
    # 设置输入形状
    input_shape = (1, 3, args.height, args.width)
    
    # 执行转换
    success = onnx_to_kmodel(args.onnx, args.output, input_shape)
    
    if success:
        # 检查输出文件是否生成
        if os.path.exists(args.output):
            file_size = os.path.getsize(args.output) / (1024 * 1024)
            print(f"kmodel文件已生成: {args.output}")
            print(f"文件大小: {file_size:.2f} MB")
        else:
            print("警告: 转换过程成功，但未找到输出文件")
    else:
        print("转换失败！")
        sys.exit(1)

if __name__ == '__main__':
    main()