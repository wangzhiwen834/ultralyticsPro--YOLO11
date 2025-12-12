"""快速测试新的 Attention 模块（带 sigmoid）"""

import torch
from ultralytics.nn.modules.block import Attention, C2PSA

def test_attention_with_sigmoid():
    """测试带 sigmoid 的 Attention 模块"""
    print("=" * 60)
    print("测试新的 Attention 模块（带 sigmoid）")
    print("=" * 60)
    
    # 测试配置
    test_cases = [
        (2, 64, 32, 32),
        (1, 128, 64, 64),
    ]
    
    for batch, channels, height, width in test_cases:
        print(f"\n测试: B={batch}, C={channels}, H={height}, W={width}")
        
        # 创建输入
        x = torch.randn(batch, channels, height, width)
        
        # 创建 Attention 模块
        attn = Attention(dim=channels)
        
        # 前向传播
        with torch.no_grad():
            output = attn(x)
        
        print(f"  输入形状: {x.shape}")
        print(f"  输出形状: {output.shape}")
        
        # 验证
        assert output.shape == x.shape, f"形状不匹配！"
        print(f"  [通过] 形状验证成功")
        
        # 检查是否有 NaN 或 Inf
        assert not torch.isnan(output).any(), "输出包含 NaN！"
        assert not torch.isinf(output).any(), "输出包含 Inf！"
        print(f"  [通过] 数值验证成功")
    
    print("\n" + "=" * 60)
    print("[成功] 所有测试通过！新的 Attention 模块工作正常")
    print("=" * 60)

def test_c2psa():
    """测试 C2PSA 模块"""
    print("\n" + "=" * 60)
    print("测试 C2PSA 模块")
    print("=" * 60)
    
    batch, channels, height, width = 2, 256, 32, 32
    x = torch.randn(batch, channels, height, width)
    
    c2psa = C2PSA(c1=channels, c2=channels, n=1, e=0.5)
    
    with torch.no_grad():
        output = c2psa(x)
    
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output.shape}")
    
    assert output.shape == x.shape
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()
    
    print(f"  [通过] C2PSA 模块工作正常")
    print("=" * 60)

if __name__ == "__main__":
    try:
        test_attention_with_sigmoid()
        test_c2psa()
        
        print("\n" + "=" * 60)
        print("✓ 所有验证通过！可以开始训练了")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()


