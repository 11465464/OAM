import torch
import numpy as np
import sys
import os


def test_environment():
    """测试环境配置"""
    print("=" * 50)
    print("环境测试")
    print("=" * 50)

    # PyTorch信息
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU数量: {torch.cuda.device_count()}")

        # 测试GPU内存
        torch.cuda.empty_cache()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"GPU内存: {gpu_memory:.1f} GB")
    else:
        print("警告: 未检测到CUDA，将使用CPU训练，速度会很慢")

    # Python信息
    print(f"Python版本: {sys.version}")
    print(f"工作目录: {os.getcwd()}")

    # 测试基本导入
    try:
        import einops
        import tqdm
        import matplotlib
        print("基本依赖库导入成功")
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请安装缺失的依赖库")

    print("=" * 50)


if __name__ == "__main__":
    test_environment()