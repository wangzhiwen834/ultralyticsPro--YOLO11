#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查nncase可用的目标平台和功能
"""

import nncase
import sys

def check_nncase_info():
    """检查nncase版本和功能"""
    print(f"nncase版本: {nncase.__version__}")
    print("检查nncase功能...")
    
    try:
        # 尝试获取可用的目标平台
        print("\n尝试列出可用的目标平台...")
        # 注意：不同版本的nncase可能有不同的API
        try:
            # 测试1：尝试直接列出目标
            import inspect
            print(f"nncase模块内容: {dir(nncase)}")
            
            # 测试2：尝试创建Compiler看看有什么目标
            print("\n尝试创建Compiler实例...")
            options = nncase.CompileOptions()
            print(f"CompileOptions可用属性: {dir(options)}")
            
            # 尝试设置不同的目标名称
            test_targets = ['k230', 'k210', 'cpu', 'gpu', 'default']
            print("\n测试可用的目标平台:")
            
            for target in test_targets:
                try:
                    options.target = target
                    print(f"  ✓ 目标 '{target}' 可设置")
                except Exception as e:
                    print(f"  ✗ 目标 '{target}' 不可用: {e}")
                    
        except Exception as e:
            print(f"列出目标平台时出错: {e}")
            import traceback
            traceback.print_exc()
            
    except Exception as e:
        print(f"检查过程中出错: {e}")
        return False
    
    return True

def main():
    print("开始检查nncase信息...")
    success = check_nncase_info()
    
    print("\n=== 结论 ===")
    if not success:
        print("检查失败，请安装正确版本的nncase")
        print("注意：K230可能需要nncase 1.9版本")
        sys.exit(1)
    else:
        print("检查完成，请根据结果选择合适的目标平台")

if __name__ == '__main__':
    main()