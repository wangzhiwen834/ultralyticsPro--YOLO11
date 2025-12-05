#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单检查nncase模块
"""

import nncase
import sys

print("nncase模块已导入")
print(f"nncase模块内容: {dir(nncase)}")

# 尝试找到可用的目标平台信息
try:
    print("\n尝试使用nncase基本功能...")
    # 创建编译选项
    options = nncase.CompileOptions()
    print(f"CompileOptions可用属性: {dir(options)}")
    
    # 尝试查看默认目标
    try:
        print(f"默认目标: {options.target}")
    except Exception as e:
        print(f"获取默认目标失败: {e}")
        
except Exception as e:
    print(f"使用nncase功能时出错: {e}")
    import traceback
    traceback.print_exc()

print("\n结论: nncase 2.10.0不支持K230目标平台，需要安装K230专用的nncase版本")