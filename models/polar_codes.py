# polar_codes.py
"""
基于MATLAB库的Polar码Python实现 - 完整版
"""

import numpy as np
import torch
from typing import Tuple, Optional

# 导入我们新的完整Polar码实现 - 增强导入逻辑
import sys
import os

try:
    # 首先尝试相对导入（作为模块使用时）
    from .polar_encoder import PolarEncoder as _PolarEncoderImpl
    from .polar_decoder import PolarDecoderComplete

    POLAR_AVAILABLE = True
except ImportError as e:
    # 尝试绝对导入（直接运行时）
    try:
        # 获取当前文件所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 将当前目录添加到Python路径
        sys.path.insert(0, current_dir)

        from polar_encoder import PolarEncoder as _PolarEncoderImpl
        from polar_decoder import PolarDecoderComplete

        POLAR_AVAILABLE = True
    except ImportError:
        POLAR_AVAILABLE = False
        print(f"警告: Polar码模块未正确导入: {e}")
        print(f"将继续使用简化实现")


class PolarConfig:
    """Polar码配置类"""

    def __init__(self, N=64, K=32, design='ga', design_snr_db=1.0,
                 list_size=32, sc_flip_T=6, use_scl=True, use_crc=True, crc_size=16):
        # 验证参数
        if N <= 0:
            raise ValueError(f"N必须为正数，得到N={N}")
        if K <= 0 or K > N:
            raise ValueError(f"K必须在(0, N]范围内，得到K={K}, N={N}")

        # 确保码长是2的幂
        self.original_N = N
        n = int(np.ceil(np.log2(N)))
        self.N = 2 ** n

        if self.N != self.original_N:
            print(f"注意: Polar码长已调整为最近的2的幂: {self.original_N} -> {self.N}")

        self.K = K  # 原始信息位
        self.design = design
        self.design_snr_db = design_snr_db
        self.list_size = list_size
        self.sc_flip_T = sc_flip_T
        self.use_scl = use_scl
        self.use_crc = use_crc
        self.crc_size = crc_size if use_crc else 0
        self.rate = K / N if N > 0 else 0


class PolarEncoderNew:
    """基于MATLAB库的Polar编码器"""

    def __init__(self, N: int, K: int, code_rate: float = None,
                 construction_method=0, design_snr_dB=0, sigma=0.9, crc_size=0):
        # 验证参数
        if N <= 0:
            raise ValueError(f"N必须为正数，得到N={N}")
        if K <= 0 or K > N:
            raise ValueError(f"K必须在(0, N]范围内，得到K={K}, N={N}")

        self.N = N
        self.K = K
        self.rate = K / N
        self.crc_size = crc_size

        if POLAR_AVAILABLE:
            # 使用我们的Python实现 - 注意：使用_PolarEncoderImpl，不是PolarEncoder
            self.encoder = _PolarEncoderImpl(
                N=N, K=K,
                construction_method=construction_method,
                design_snr_dB=design_snr_dB,
                sigma=sigma,
                crc_size=crc_size
            )
            self._use_python = True
            print(f"✅ 使用完整Python Polar编码器 (N={N}, K={K})")
        else:
            self._use_python = False
            print(f"⚠️  Polar编码器不可用，将使用简化实现")

    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        """编码信息比特"""
        if not self._use_python:
            # 简化实现
            if len(info_bits) < self.K:
                padded = np.zeros(self.K, dtype=int)
                padded[:len(info_bits)] = info_bits
                info_bits = padded
            elif len(info_bits) > self.K:
                info_bits = info_bits[:self.K]

            repeats = self.N // self.K + 1
            encoded = np.tile(info_bits, repeats)[:self.N]
            return encoded

        # 使用我们的Polar编码器
        return self.encoder.encode(info_bits)

    def get_info_indices(self):
        """获取信息位索引"""
        if self._use_python:
            return self.encoder.get_info_positions()
        else:
            return list(range(self.K))


class PolarDecoderNew:
    """基于MATLAB库的完整Polar解码器"""

    def __init__(self, N: int, K: int, encoder: PolarEncoderNew = None):
        # 验证参数
        if N <= 0:
            raise ValueError(f"N必须为正数，得到N={N}")
        if K <= 0 or K > N:
            raise ValueError(f"K必须在(0, N]范围内，得到K={K}, N={N}")

        self.N = N
        self.K = K
        self.rate = K / N

        if encoder is not None and POLAR_AVAILABLE:
            self.encoder = encoder.encoder
            self.decoder = PolarDecoderComplete(encoder.encoder)  # 使用完整译码器
            self._use_python = True
            print(f"✅ 使用完整Python Polar解码器 (N={N}, K={K})")
            print(f"   支持算法: SC, SCL, BP, SCAN")
        else:
            self._use_python = False
            print(f"⚠️  Polar解码器不可用，将使用简化实现")

    def sc_decode(self, llr: np.ndarray) -> np.ndarray:
        """SC解码"""
        if not self._use_python:
            # 简化实现
            decoded_bits = np.where(llr >= 0, 0, 1)
            return decoded_bits[:self.K]

        return self.decoder.decode(llr, method='sc')

    def scl_decode(self, llr: np.ndarray, list_size: int = 8) -> np.ndarray:
        """SCL解码"""
        if not self._use_python:
            return self.sc_decode(llr)

        return self.decoder.decode(llr, method='scl', list_size=list_size)

    def bp_decode(self, llr: np.ndarray, max_iter: int = 40) -> np.ndarray:
        """BP解码"""
        if not self._use_python:
            return self.sc_decode(llr)

        return self.decoder.decode(llr, method='bp', max_iter=max_iter)

    def scan_decode(self, llr: np.ndarray, iter_num: int = 4) -> np.ndarray:
        """SCAN解码"""
        if not self._use_python:
            return self.sc_decode(llr)

        return self.decoder.decode(llr, method='scan', scan_iter=iter_num)

    def decode(self, llr: np.ndarray, use_scl: bool = False,
               list_size: int = 8, method: str = None, **kwargs) -> np.ndarray:
        """解码接口 - 支持额外参数"""
        if method is not None:
            if method == 'sc':
                return self.sc_decode(llr)
            elif method == 'scl':
                # 从kwargs或默认值获取list_size
                actual_list_size = kwargs.get('list_size', list_size)
                return self.scl_decode(llr, actual_list_size)
            elif method == 'bp':
                # 从kwargs获取max_iter
                max_iter = kwargs.get('max_iter', 40)
                return self.bp_decode(llr, max_iter)
            elif method == 'scan':
                # 从kwargs获取iter_num
                iter_num = kwargs.get('scan_iter', kwargs.get('iter_num', 4))
                return self.scan_decode(llr, iter_num)
            else:
                raise ValueError(f"不支持的解码方法: {method}")

        # 向后兼容
        if use_scl:
            return self.scl_decode(llr, list_size)
        else:
            return self.sc_decode(llr)


# 为了向后兼容，提供别名
PolarEncoder = PolarEncoderNew
PolarDecoder = PolarDecoderNew


class PolarSystemNew:
    """Polar系统封装 (完整版)"""

    def __init__(self, config: PolarConfig):
        self.config = config

        # 确定构造方法
        construction_method = 0 if config.design == 'ba' else 1
        design_snr_dB = config.design_snr_db

        # 创建编码器
        self.encoder = PolarEncoderNew(
            N=config.N,
            K=config.K,
            construction_method=construction_method,
            design_snr_dB=design_snr_dB,
            sigma=0.9,  # 对于GA方法
            crc_size=config.crc_size if config.use_crc else 0
        )

        # 创建解码器
        self.decoder = PolarDecoderNew(config.N, config.K, self.encoder)

    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        """编码"""
        return self.encoder.encode(info_bits)

    def decode(self, llr: np.ndarray, use_scl: bool = False,
               method: str = None, **kwargs) -> np.ndarray:
        """解码"""
        # 如果有明确的method参数，使用method
        if method is not None:
            return self.decoder.decode(llr, method=method, **kwargs)
        else:
            # 否则使用use_scl参数
            if use_scl:
                return self.decoder.decode(llr, use_scl=True, **kwargs)
            else:
                return self.decoder.decode(llr, **kwargs)

    def get_info_indices(self):
        return self.encoder.get_info_indices()

    def test_noiseless(self, info_bits: np.ndarray) -> Tuple[np.ndarray, bool]:
        """无噪声测试"""
        encoded = self.encode(info_bits)

        # 创建LLR：编码比特为0 -> +50, 编码比特为1 -> -50
        llr = np.where(encoded == 0, 50.0, -50.0)

        decoded = self.decode(llr)
        return decoded, np.array_equal(info_bits[:self.config.K], decoded)