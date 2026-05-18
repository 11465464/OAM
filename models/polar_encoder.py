"""
Polar码编码器 - Python实现
基于MATLAB pencode.m转换
"""
import numpy as np
import pickle
import os


class PolarEncoder:
    """Polar码编码器"""

    def __init__(self, N=256, K=128, design_snr_dB=0, sigma=0.9,
                 construction_method=0, crc_size=0):
        """
        初始化Polar编码器

        参数:
            N: 码长 (必须为2的幂)
            K: 信息位长度
            design_snr_dB: 设计信噪比 (Bhattacharyya方法)
            sigma: 噪声方差 (GA方法)
            construction_method: 构造方法 (0: Bhattacharyya, 1: GA)
            crc_size: CRC校验位大小
        """
        # 验证并调整码长为2的幂
        n = int(np.ceil(np.log2(N)))
        self.N = 2 ** n
        self.K = K
        self.n = n
        self.crc_size = crc_size

        #print(f"初始化Polar码编码器: N={self.N}, K={self.K}, n={self.n}")

        # 初始化数据结构
        self._init_data_structures()

        # 构造Polar码 (信息位/冻结位)
        self.construct_polar_code(construction_method, design_snr_dB, sigma)

        # 计算比特反序索引
        self._compute_bitreversed_indices()

        # 生成生成矩阵
        self._compute_generator_matrix()

        # 如果有CRC，生成CRC矩阵
        if crc_size > 0:
            self._generate_crc_matrix()

    def _init_data_structures(self):
        """初始化数据结构"""
        self.FZlookup = np.zeros(self.N, dtype=int)  # -1: 信息位, 0: 冻结位
        self.bitreversed_indices = None
        self.generator_matrix = None
        self.crc_matrix = None

    def _compute_bitreversed_indices(self):
        """计算比特反序索引"""
        self.bitreversed_indices = np.zeros(self.N, dtype=int)
        for i in range(self.N):
            # 将索引转换为二进制，反序，再转回十进制
            bin_str = format(i, f'0{self.n}b')
            reversed_bin = bin_str[::-1]
            self.bitreversed_indices[i] = int(reversed_bin, 2)

    def _compute_generator_matrix(self):
        """计算生成矩阵 F ⊗ n"""
        # F = [[1, 0], [1, 1]]
        F = np.array([[1, 0], [1, 1]], dtype=int)

        # 计算n次克罗内克积
        G = F.copy()
        for i in range(1, self.n):
            G = np.kron(G, F)

        # 只取模2运算
        self.generator_matrix = G % 2
        return self.generator_matrix

    def _generate_crc_matrix(self):
        """生成CRC矩阵"""
        if self.crc_size > 0:
            # 生成随机的CRC生成多项式矩阵
            self.crc_matrix = np.random.randint(0, 2, size=(self.crc_size, self.K))

    def construct_polar_code(self, method=0, design_snr_dB=0, sigma=0.9):
        """
        构造Polar码 (确定信息位和冻结位)

        参数:
            method: 构造方法 (0: Bhattacharyya, 1: GA)
            design_snr_dB: 设计信噪比
            sigma: 噪声方差
        """
        if method == 0:
            indices = self._bhattacharyya_construction(design_snr_dB)
        else:
            indices = self._ga_construction(sigma)

        # 设置信息位索引
        self.FZlookup[:] = 0  # 全部初始化为冻结位
        if self.crc_size == 0:
            # 如果没有CRC，前K个位置为信息位
            info_indices = indices[:self.K]
        else:
            # 如果有CRC，前K+crc_size个位置为信息位
            info_indices = indices[:self.K + self.crc_size]

        self.FZlookup[info_indices] = -1  # 标记为信息位
        print(f"信息位数量: {np.sum(self.FZlookup == -1)}")

    def _bhattacharyya_construction(self, design_snr_dB):
        """Bhattacharyya参数法构造Polar码"""
        # 计算Bhattacharyya参数
        design_snr_num = 10 ** (design_snr_dB / 10)

        # 初始化Z参数
        z = np.zeros(self.N)
        z[0] = np.exp(-design_snr_num)

        # 递归计算Z参数
        for level in range(1, self.n + 1):
            B = 2 ** level
            for j in range(B // 2):
                T = z[j]
                # z[j] = 2*T - T^2 (近似)
                z[j] = 2 * T - T ** 2
                z[B // 2 + j] = T ** 2

        # 对Z参数排序，选择最小的K个作为信息位
        sorted_indices = np.argsort(z)
        return sorted_indices

    def _ga_construction(self, sigma):
        """高斯近似法构造Polar码"""
        # 初始化均值LLR
        mean_llr = 2 / (sigma ** 2)
        channels = mean_llr * np.ones(self.N)

        # 递归计算信道参数
        for i in range(1, self.n + 1):
            c1 = channels[0::2]
            c2 = channels[1::2]

            # 使用近似公式计算
            phi_c1 = self._phi_function(c1)
            phi_c2 = self._phi_function(c2)

            # 合并信道
            channels = np.concatenate([
                self._phi_inverse(1 - (1 - phi_c1) * (1 - phi_c2)),
                c1 + c2
            ])

        # 对信道容量排序，选择最大的K个作为信息位
        sorted_indices = np.argsort(channels)[::-1]  # 降序排列
        return sorted_indices

    def _phi_function(self, x):
        """phi(x)函数 (高斯近似)"""
        # 近似实现
        return np.exp(-0.4527 * x ** 0.86 + 0.0218)

    def _phi_inverse(self, y):
        """phi(x)的反函数"""
        # 安全实现，避免除零和无效值
        with np.errstate(divide='ignore', invalid='ignore'):
            # 限制y的范围，避免log(0)
            y_clamped = np.clip(y, 1e-10, 1.0 - 1e-10)
            
            # 计算反函数
            log_term = -np.log(y_clamped)
            numerator = log_term - 0.0218
            denominator = -0.4527
            result = (numerator / denominator) ** (1 / 0.86)
            
            # 处理可能的NaN和无穷大
            result = np.nan_to_num(result, nan=100.0, posinf=100.0, neginf=0.0)
            
            return result

    def encode(self, info_bits):
        """
        Polar编码

        参数:
            info_bits: 信息比特 (长度为K)

        返回:
            encoded_bits: 编码后的比特 (长度为N)
        """
        # 如果有CRC，计算CRC校验位
        if self.crc_size > 0:
            crc_bits = self._compute_crc(info_bits)
            u = np.concatenate([info_bits, crc_bits])
        else:
            u = info_bits

        # 创建编码向量x
        x = self.FZlookup.copy()

        # 用信息比特替换信息位
        info_positions = np.where(x == -1)[0]
        x[info_positions] = u[:len(info_positions)]

        # 比特反序
        x = x[self.bitreversed_indices]

        # 编码: y = x * G mod 2
        encoded_bits = np.dot(x, self.generator_matrix) % 2

        return encoded_bits.astype(np.uint8)

    def _compute_crc(self, info_bits):
        """计算CRC校验位"""
        if self.crc_size == 0:
            return np.array([], dtype=int)

        # 矩阵乘法计算CRC
        crc = np.dot(self.crc_matrix, info_bits) % 2
        return crc

    def get_info_positions(self):
        """获取信息位位置"""
        return np.where(self.FZlookup == -1)[0]

    def get_frozen_positions(self):
        """获取冻结位位置"""
        return np.where(self.FZlookup == 0)[0]

    def save_config(self, filename):
        """保存Polar码配置"""
        config = {
            'N': self.N,
            'K': self.K,
            'n': self.n,
            'FZlookup': self.FZlookup,
            'bitreversed_indices': self.bitreversed_indices,
            'crc_size': self.crc_size,
            'crc_matrix': self.crc_matrix if hasattr(self, 'crc_matrix') else None
        }

        with open(filename, 'wb') as f:
            pickle.dump(config, f)
        print(f"Polar码配置已保存到 {filename}")

    def load_config(self, filename):
        """加载Polar码配置"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                config = pickle.load(f)

            self.N = config['N']
            self.K = config['K']
            self.n = config['n']
            self.FZlookup = config['FZlookup']
            self.bitreversed_indices = config['bitreversed_indices']
            self.crc_size = config['crc_size']
            self.crc_matrix = config['crc_matrix']

            # 重新计算生成矩阵
            self._compute_generator_matrix()
            print(f"Polar码配置已从 {filename} 加载")
            return True
        return False