"""
完整的Polar译码器 - 基于MATLAB代码的完整Python实现
支持SC、SCL、BP、SCAN等多种译码算法
"""

import numpy as np
from typing import Tuple, List, Optional
import math


class PolarDecoderComplete:
    """完整的Polar译码器（基于MATLAB代码）"""

    def __init__(self, encoder):
        """
        初始化Polar译码器

        参数:
            encoder: PolarEncoder实例
        """
        self.encoder = encoder
        self.N = encoder.N
        self.K = encoder.K
        self.n = encoder.n
        self.FZlookup = encoder.FZlookup
        self.crc_size = encoder.crc_size

        # 计算比特反序索引
        self._compute_bitreversed_indices()

        # SCL译码参数
        self.list_size = 8
        self.max_iter = 40  # BP最大迭代次数
        self.scan_iter = 4  # SCAN迭代次数

        #print(f"初始化完整Polar译码器: N={self.N}, K={self.K}")

    def _compute_bitreversed_indices(self):
        """计算比特反序索引"""
        self.bitreversed_indices = np.zeros(self.N, dtype=int)
        for i in range(self.N):
            bin_str = format(i, f'0{self.n}b')
            reversed_bin = bin_str[::-1]
            self.bitreversed_indices[i] = int(reversed_bin, 2)

    def fFunction(self, a, b):
        """
        f函数: f(a, b) = sign(a)*sign(b)*min(|a|, |b|)
        对应MATLAB的fFunction.m
        """
        return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))

    def gFunction(self, a, b, c):
        """
        g函数: g(a, b, c) = b + (1-2c)*a
        """
        return b + (1 - 2 * c) * a

    # ===================== SC译码 =====================

    def polar_SC_decode(self, initial_llr):
        """
        SC译码算法
        对应MATLAB的polar_SC_decode.m
        """
        N = self.N
        n = self.n

        # 初始化L和B矩阵
        self.L = np.zeros((N, n + 1))
        self.B = np.zeros((N, n + 1), dtype=int)
        self.L[:, n] = initial_llr

        for phi in range(N):
            self._updateL_SC(n, phi)

            if self.FZlookup[phi] == 0:
                self.B[phi, 0] = 0
            else:
                if self.L[phi, 0] < 0:
                    self.B[phi, 0] = 1
                else:
                    self.B[phi, 0] = 0

            if phi % 2 == 1:
                self._updateB_SC(n, phi)

        # 提取信息位
        info_positions = np.where(self.FZlookup == -1)[0]
        decoded_bits = self.B[info_positions, 0]

        return decoded_bits[:self.K]

    def _updateL_SC(self, lambda_, phi):
        """
        更新L矩阵 - SC译码
        对应MATLAB的updateL.m
        """
        if lambda_ == 0:
            return

        psi = phi // 2

        if phi % 2 == 0:
            self._updateL_SC(lambda_ - 1, psi)

        for omega in range(2 ** (self.n - lambda_)):
            if phi % 2 == 0:
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)
                self.L[phi + omega * 2 ** lambda_, self.n - lambda_] = self.fFunction(
                    self.L[idx1, self.n - lambda_ + 1],
                    self.L[idx2, self.n - lambda_ + 1]
                )
            else:
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)

                if self.B[phi - 1 + omega * 2 ** lambda_, self.n - lambda_] == 0:
                    self.L[phi + omega * 2 ** lambda_, self.n - lambda_] = (
                            self.L[idx2, self.n - lambda_ + 1] + self.L[idx1, self.n - lambda_ + 1]
                    )
                else:
                    self.L[phi + omega * 2 ** lambda_, self.n - lambda_] = (
                            self.L[idx2, self.n - lambda_ + 1] - self.L[idx1, self.n - lambda_ + 1]
                    )

    def _updateB_SC(self, lambda_, phi):
        """
        更新B矩阵 - SC译码
        对应MATLAB的updateB.m
        """
        psi = phi // 2

        if phi % 2 == 1:
            for omega in range(2 ** (self.n - lambda_)):
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)

                self.B[idx1, self.n - lambda_ + 1] = (
                        self.B[phi - 1 + omega * 2 ** lambda_, self.n - lambda_] ^
                        self.B[phi + omega * 2 ** lambda_, self.n - lambda_]
                )
                self.B[idx2, self.n - lambda_ + 1] = self.B[phi + omega * 2 ** lambda_, self.n - lambda_]

            if psi % 2 == 1:
                self._updateB_SC(lambda_ - 1, psi)

    # ===================== SCL译码 =====================

    def polar_SCL_decode(self, llr, list_size=8, is_crc_check=True):
        """
        SCL译码算法
        对应MATLAB的polar_SCL_decode.m
        """
        # 初始化数据结构
        self._initializeDataStructures(list_size)

        # 分配初始路径
        l_index = self._assignInitialPath()

        # 获取数组指针
        s_index = self._getArrayPointer_P(0, l_index)

        # 设置初始LLR
        start_idx = self._get_i_scl(0, 0, s_index)
        end_idx = self._get_i_scl(0, self.N - 1, s_index)
        self.llr_scl[start_idx:end_idx + 1] = llr[:self.N]

        # 主译码循环
        for phi in range(self.N):
            self._recursivelyCalcP_scl(self.n, phi)

            if self.FZlookup[phi] == 0:
                self._continuePaths_FrozenBit(phi)
            else:
                self._continuePaths_UnfrozenBit(phi)

            if phi % 2 == 1:
                self._recursivelyUpdateC_scl(self.n, phi)

        # 找到最可能的路径
        l_index = self._findMostProbablePath(is_crc_check)

        # 获取解码结果
        c_m = self._getArrayPointer_C(self.n, l_index)
        info = self.i_scl[c_m, :]

        # 转换为软判决输出
        u_llr = (1 - 2 * info)

        # 提取信息位
        info_positions = np.where(self.FZlookup == -1)[0]
        decoded = u_llr[info_positions]

        # 硬判决
        decoded_bits = np.where(decoded > 0, 0, 1)[:self.K]

        return decoded_bits

    def _initializeDataStructures(self, list_size):
        """
        初始化SCL数据结构
        对应MATLAB的initializeDataStructures.m
        """
        self.list_size = list_size
        N = self.N
        n = self.n

        # 路径管理
        self.inactivePathIndices = np.zeros(list_size, dtype=int)
        self.inactivePathIndicesSize = 0
        self.activePathArray = np.zeros(list_size, dtype=int)
        self.pathIndexToArrayIndex = np.zeros((n + 1, list_size), dtype=int)

        # 数组管理
        self.inactiveArrayIndices = np.zeros((n + 1, list_size), dtype=int)
        self.inactiveArrayIndicesSize = np.zeros(n + 1, dtype=int)
        self.arrayReferenceCount = np.zeros((n + 1, list_size), dtype=int)

        # LLR和路径度量
        self.llr_scl = np.zeros(list_size * (2 * N - 1))
        self.llr_path_metric = np.zeros(list_size)

        # C和I数组
        self.c_scl = np.zeros((list_size * (2 * N - 1), 2), dtype=int)
        self.i_scl = np.zeros((list_size, N), dtype=int)

        # 偏移量
        self.lambda_offset = (2 ** (n - np.arange(n + 1)) - 1)
        self.list_offset = np.arange(list_size + 1) * (2 * N - 1)

        # 初始化数组
        for lambda_ in range(n + 1):
            for i_list in range(list_size):
                self.inactiveArrayIndices[lambda_, i_list] = i_list
            self.inactiveArrayIndicesSize[lambda_] = list_size

        # 初始化路径
        for i_list in range(list_size):
            self.activePathArray[i_list] = 0
            self.inactivePathIndices[i_list] = i_list

        self.inactivePathIndicesSize = list_size

    def _assignInitialPath(self):
        """
        分配初始路径
        对应MATLAB的assignInitialPath.m
        """
        l_index = self.inactivePathIndices[self.inactivePathIndicesSize - 1]
        self.inactivePathIndicesSize -= 1
        self.activePathArray[l_index] = 1

        for lambda_ in range(self.n + 1):
            s = self.inactiveArrayIndices[lambda_, self.inactiveArrayIndicesSize[lambda_] - 1]
            self.inactiveArrayIndicesSize[lambda_] -= 1
            self.pathIndexToArrayIndex[lambda_, l_index] = s
            self.arrayReferenceCount[lambda_, s] = 1

        return l_index

    def _get_i_scl(self, lambda_, beta, list_index):
        """
        计算i_scl索引
        对应MATLAB的get_i_scl.m
        """
        return beta + self.lambda_offset[lambda_] + self.list_offset[list_index]

    def _getArrayPointer_P(self, lambda_, l_index):
        """
        获取P数组指针
        对应MATLAB的getArrayPointer_P.m
        """
        s = self.pathIndexToArrayIndex[lambda_, l_index]

        if self.arrayReferenceCount[lambda_, s] == 1:
            return s

        # 需要复制数组
        s_p = self.inactiveArrayIndices[lambda_, self.inactiveArrayIndicesSize[lambda_] - 1]
        self.inactiveArrayIndicesSize[lambda_] -= 1

        # 计算索引范围
        m = self.n
        i_s_p_start = self._get_i_scl(lambda_, 0, s_p)
        i_s_p_end = self._get_i_scl(lambda_, 2 ** (m - lambda_) - 1, s_p)
        i_s_start = self._get_i_scl(lambda_, 0, s)
        i_s_end = self._get_i_scl(lambda_, 2 ** (m - lambda_) - 1, s)

        # 复制数据
        self.c_scl[i_s_p_start:i_s_p_end + 1, :] = self.c_scl[i_s_start:i_s_end + 1, :]
        self.llr_scl[i_s_p_start:i_s_p_end + 1] = self.llr_scl[i_s_start:i_s_end + 1]

        # 更新引用计数
        self.arrayReferenceCount[lambda_, s] -= 1
        self.arrayReferenceCount[lambda_, s_p] = 1
        self.pathIndexToArrayIndex[lambda_, l_index] = s_p

        return s_p

    def _getArrayPointer_C(self, lambda_, l_index):
        """
        获取C数组指针
        对应MATLAB的getArrayPointer_C.m
        """
        s = self.pathIndexToArrayIndex[lambda_, l_index]

        if self.arrayReferenceCount[lambda_, s] == 1:
            return s

        # 需要复制数组
        s_p = self.inactiveArrayIndices[lambda_, self.inactiveArrayIndicesSize[lambda_] - 1]
        self.inactiveArrayIndicesSize[lambda_] -= 1

        # 计算索引范围
        m = self.n
        i_s_p_start = self._get_i_scl(lambda_, 0, s_p)
        i_s_p_end = self._get_i_scl(lambda_, 2 ** (m - lambda_) - 1, s_p)
        i_s_start = self._get_i_scl(lambda_, 0, s)
        i_s_end = self._get_i_scl(lambda_, 2 ** (m - lambda_) - 1, s)

        # 复制数据
        self.llr_scl[i_s_p_start:i_s_p_end + 1] = self.llr_scl[i_s_start:i_s_end + 1]
        self.c_scl[i_s_p_start:i_s_p_end + 1, :] = self.c_scl[i_s_start:i_s_end + 1, :]

        # 更新引用计数
        self.arrayReferenceCount[lambda_, s] -= 1
        self.arrayReferenceCount[lambda_, s_p] = 1
        self.pathIndexToArrayIndex[lambda_, l_index] = s_p

        return s_p

    def _recursivelyCalcP_scl(self, lambda_, phi):
        """
        递归计算P
        对应MATLAB的recursivelyCalcP_scl.m
        """
        if lambda_ == 0:
            return

        psi = phi // 2

        if phi % 2 == 0:
            self._recursivelyCalcP_scl(lambda_ - 1, psi)

        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            l_index_1 = self._getArrayPointer_P(lambda_, l_index)
            l_index_2 = self._getArrayPointer_P(lambda_ - 1, l_index)
            l_index_3 = self._getArrayPointer_C(lambda_, l_index)

            for beta in range(2 ** (self.n - lambda_)):
                p_index_1 = self._get_i_scl(lambda_ - 1, 2 * beta, l_index_2)
                p_index_2 = self._get_i_scl(lambda_ - 1, 2 * beta + 1, l_index_2)
                p_index_3 = self._get_i_scl(lambda_, beta, l_index_1)
                c_index_3 = self._get_i_scl(lambda_, beta, l_index_3)

                if phi % 2 == 0:
                    # 使用稳定的计算方法
                    a = self.llr_scl[p_index_1]
                    b = self.llr_scl[p_index_2]

                    # 避免数值溢出
                    if max(abs(a), abs(b)) < 40:
                        self.llr_scl[p_index_3] = np.log(
                            (np.exp(a + b) + 1) / (np.exp(a) + np.exp(b))
                        )
                    else:
                        self.llr_scl[p_index_3] = np.sign(a) * np.sign(b) * min(abs(a), abs(b))
                else:
                    u_p = self.c_scl[c_index_3, 0]
                    self.llr_scl[p_index_3] = ((-1) ** u_p) * self.llr_scl[p_index_1] + self.llr_scl[p_index_2]

    def _continuePaths_FrozenBit(self, phi):
        """
        继续路径 - 冻结位
        对应MATLAB的continuePaths_FrozenBit.m
        """
        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            l_index_1 = self._getArrayPointer_C(self.n, l_index)
            llr_idx = self._get_i_scl(self.n, 0, l_index_1)
            llr_val = self.llr_scl[llr_idx]

            # 设置C为0
            self.c_scl[llr_idx, phi % 2] = 0

            # 更新路径度量
            self.llr_path_metric[l_index] += self._log1pexp(-llr_val)

    def _continuePaths_UnfrozenBit(self, phi):
        """
        继续路径 - 非冻结位
        对应MATLAB的continuePaths_UnfrozenBit.m
        """
        # 计算所有可能分支的概率
        probForks = np.full((self.list_size, 2), -np.inf)
        index = 0

        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            l_index_1 = self._getArrayPointer_P(self.n, l_index)
            llr_idx = self._get_i_scl(self.n, 0, l_index_1)
            llr_val = self.llr_scl[llr_idx]

            # 计算两种选择的负路径度量（用于排序）
            probForks[l_index, 0] = -(self.llr_path_metric[l_index] + self._log1pexp(-llr_val))
            probForks[l_index, 1] = -(self.llr_path_metric[l_index] + self._log1pexp(llr_val))
            index += 1

        # 确定要保留的路径数
        rho = min(2 * index, self.list_size)

        # 排序并选择阈值
        all_probs = probForks.flatten()
        sorted_probs = np.sort(all_probs)[::-1]  # 降序
        threshold = sorted_probs[rho - 1]

        # 确定要保留哪些分支
        contForks = np.zeros((self.list_size, 2), dtype=int)
        num_populated = 0

        for l_index in range(self.list_size):
            for j in range(2):
                if num_populated >= rho:
                    break
                if probForks[l_index, j] > threshold:
                    contForks[l_index, j] = 1
                    num_populated += 1

        # 处理相等的情况
        if num_populated < rho:
            for l_index in range(self.list_size):
                for j in range(2):
                    if num_populated >= rho:
                        break
                    if probForks[l_index, j] == threshold and contForks[l_index, j] == 0:
                        contForks[l_index, j] = 1
                        num_populated += 1

        # 杀死不需要的路径
        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            if contForks[l_index, 0] == 0 and contForks[l_index, 1] == 0:
                self._killPath(l_index)

        # 处理保留的路径
        for l_index in range(self.list_size):
            if contForks[l_index, 0] == 0 and contForks[l_index, 1] == 0:
                continue

            l_index_1 = self._getArrayPointer_C(self.n, l_index)
            llr_idx = self._get_i_scl(self.n, 0, l_index_1)
            llr_val = self.llr_scl[llr_idx]

            if contForks[l_index, 0] == 1 and contForks[l_index, 1] == 1:
                # 两条路径都保留，需要克隆
                self.c_scl[llr_idx, phi % 2] = 0
                self.i_scl[l_index_1, phi] = 0

                # 克隆路径
                l_p = self._clonePath(l_index)
                l_index_2 = self._getArrayPointer_C(self.n, l_p)

                # 复制历史信息
                self.i_scl[l_index_2, :phi] = self.i_scl[l_index_1, :phi]
                self.c_scl[self._get_i_scl(self.n, 0, l_index_2), phi % 2] = 1
                self.i_scl[l_index_2, phi] = 1

                # 更新路径度量
                self.llr_path_metric[l_index] += self._log1pexp(-llr_val)
                self.llr_path_metric[l_p] += self._log1pexp(llr_val)

            elif contForks[l_index, 0] == 1:
                # 只保留比特0的路径
                self.c_scl[llr_idx, phi % 2] = 0
                self.i_scl[l_index_1, phi] = 0
                self.llr_path_metric[l_index] += self._log1pexp(-llr_val)

            else:
                # 只保留比特1的路径
                self.c_scl[llr_idx, phi % 2] = 1
                self.i_scl[l_index_1, phi] = 1
                self.llr_path_metric[l_index] += self._log1pexp(llr_val)

    def _clonePath(self, l_index):
        """
        克隆路径
        对应MATLAB的clonePath.m
        """
        l_p_index = self.inactivePathIndices[self.inactivePathIndicesSize - 1]
        self.inactivePathIndicesSize -= 1
        self.activePathArray[l_p_index] = 1

        # 复制路径度量
        self.llr_path_metric[l_p_index] = self.llr_path_metric[l_index]

        # 复制数组引用
        for lambda_ in range(self.n + 1):
            s = self.pathIndexToArrayIndex[lambda_, l_index]
            self.pathIndexToArrayIndex[lambda_, l_p_index] = s
            self.arrayReferenceCount[lambda_, s] += 1

        return l_p_index

    def _killPath(self, l_index):
        """
        杀死路径
        对应MATLAB的killPath.m
        """
        self.activePathArray[l_index] = 0
        self.inactivePathIndices[self.inactivePathIndicesSize] = l_index
        self.inactivePathIndicesSize += 1

        self.llr_path_metric[l_index] = 0

        for lambda_ in range(self.n + 1):
            s = self.pathIndexToArrayIndex[lambda_, l_index]
            self.arrayReferenceCount[lambda_, s] -= 1

            if self.arrayReferenceCount[lambda_, s] == 0:
                self.inactiveArrayIndices[lambda_, self.inactiveArrayIndicesSize[lambda_]] = s
                self.inactiveArrayIndicesSize[lambda_] += 1

    def _findMostProbablePath(self, is_crc_check):
        """
        找到最可能的路径
        对应MATLAB的findMostProbablePath.m
        """
        l_p_index = 0
        p_max = np.inf
        path_with_crc = 0

        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            c_index = self._getArrayPointer_C(self.n, l_index)

            # CRC检查
            if is_crc_check and self.crc_size > 0:
                a = self.i_scl[c_index, :]
                u = a[self.FZlookup == -1]

                if not self._crc_check(u):
                    continue

            path_with_crc = 1

            if p_max > self.llr_path_metric[l_index]:
                p_max = self.llr_path_metric[l_index]
                l_p_index = l_index

        # 如果没有通过CRC检查的路径，返回最佳路径（不考虑CRC）
        if is_crc_check and path_with_crc == 0:
            return self._findMostProbablePath(False)

        return l_p_index

    def _crc_check(self, info_bits):
        """
        CRC检查
        对应MATLAB的crc_check.m
        """
        if self.crc_size == 0 or not hasattr(self.encoder, 'crc_matrix'):
            return True

        info = info_bits[:self.K]
        crc = info_bits[self.K:self.K + self.crc_size]

        computed_crc = np.dot(self.encoder.crc_matrix, info) % 2
        return np.array_equal(computed_crc, crc)

    def _recursivelyUpdateC_scl(self, lambda_, phi):
        """
        递归更新C
        对应MATLAB的recursivelyUpdateC_scl.m
        """
        if phi % 2 == 0:
            raise ValueError("Error: phi should always be odd in this function call")

        psi = phi // 2

        for l_index in range(self.list_size):
            if self.activePathArray[l_index] == 0:
                continue

            l_index_1 = self._getArrayPointer_C(lambda_, l_index)
            l_index_2 = self._getArrayPointer_C(lambda_ - 1, l_index)

            for beta in range(2 ** (self.n - lambda_)):
                p_index_1 = self._get_i_scl(lambda_, beta, l_index_1)
                p_index_2 = self._get_i_scl(lambda_ - 1, 2 * beta, l_index_2)

                self.c_scl[p_index_2, psi % 2] = (
                                                         self.c_scl[p_index_1, 0] ^ self.c_scl[p_index_1, 1]
                                                 ) % 2

                self.c_scl[p_index_2 + 1, psi % 2] = self.c_scl[p_index_1, 1]

        if psi % 2 == 1:
            self._recursivelyUpdateC_scl(lambda_ - 1, psi)

    def _log1pexp(self, x):
        """
        数值稳定的log(1+exp(x))计算
        """
        if x > 20:
            return x
        elif x < -20:
            return np.exp(x)
        else:
            return np.log(1 + np.exp(x))

    # ===================== BP译码 =====================

    def polar_BP_decode(self, initialLLRs, BP_ITER_NUM=40):
        """
        BP译码算法
        对应MATLAB的polar_BP_decode.m
        """
        n = self.n
        N = self.N

        L = np.zeros((N, n + 1))
        R = np.zeros((N, n + 1))

        L[:, n] = initialLLRs
        inf_num = 1000
        R[self.FZlookup == 0, 0] = inf_num

        for iter_num in range(BP_ITER_NUM):
            # 前向传递
            for lambda_ in range(1, n + 1):
                for phi in range(2 ** lambda_):
                    psi = phi // 2
                    for omega in range(2 ** (n - lambda_)):
                        if phi % 2 == 0:
                            idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                            idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)
                            idx3 = phi + omega * 2 ** lambda_

                            # 修复索引：确保在有效范围内
                            col_idx = n - lambda_  # 原本是 n+1-lambda_，改为 n-lambda_
                            col_idx1 = n - lambda_ + 1  # 原本是 n+2-lambda_，改为 n-lambda_+1

                            L[idx3, col_idx] = self.fFunction(
                                L[idx1, col_idx1],
                                L[idx2, col_idx1] + R[phi + 1 + omega * 2 ** lambda_, col_idx]
                            )
                        else:
                            idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                            idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)
                            idx3 = phi + omega * 2 ** lambda_

                            col_idx = n - lambda_
                            col_idx1 = n - lambda_ + 1

                            L[idx3, col_idx] = (
                                    L[idx2, col_idx1] +
                                    self.fFunction(
                                        L[idx1, col_idx1],
                                        R[phi - 1 + omega * 2 ** lambda_, col_idx]
                                    )
                            )

            # 后向传递
            for lambda_ in range(n, 0, -1):
                for phi in range(2 ** lambda_):
                    psi = phi // 2
                    if phi % 2 != 0:
                        for omega in range(2 ** (n - lambda_)):
                            idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                            idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)

                            col_idx = n - lambda_
                            col_idx1 = n - lambda_ + 1

                            R[idx1, col_idx1] = self.fFunction(
                                L[idx2, col_idx1] + R[phi + omega * 2 ** lambda_, col_idx],
                                R[phi - 1 + omega * 2 ** lambda_, col_idx]
                            )

                            R[idx2, col_idx1] = (
                                    R[phi + omega * 2 ** lambda_, col_idx] +
                                    self.fFunction(
                                        L[idx1, col_idx1],
                                        R[phi - 1 + omega * 2 ** lambda_, col_idx]
                                    )
                            )

        # 计算最终LLR
        final_llr = L[:, 0] + R[:, 0]

        # 提取信息位
        info_positions = np.where(self.FZlookup == -1)[0]
        decoded_bits = np.zeros(len(info_positions), dtype=int)

        for i, pos in enumerate(info_positions):
            decoded_bits[i] = 0 if final_llr[pos] >= 0 else 1

        return decoded_bits[:self.K]

    # ===================== SCAN译码 =====================

    def polar_SCAN_decode(self, y_llr, iter_num=4):
        """
        SCAN译码算法
        对应MATLAB的polar_SCAN_decode.m
        """
        N = self.N
        n = self.n

        L = np.zeros((N, n + 1))
        B = np.zeros((N, n + 1))

        L[:, n] = y_llr
        plus_infinity = 1000
        B[self.FZlookup == 0, 0] = plus_infinity

        for iteration in range(iter_num):
            for phi in range(N):
                self._updateLLRMap(L, B, n, phi)

                if phi % 2 != 0:
                    self._updateBitMap(L, B, n, phi)

        # 计算最终LLR
        u_llr = L[:, 0] + B[:, 0]

        # 提取信息位
        info_positions = np.where(self.FZlookup == -1)[0]
        decoded_bits = np.zeros(len(info_positions), dtype=int)

        for i, pos in enumerate(info_positions):
            decoded_bits[i] = 0 if u_llr[pos] >= 0 else 1

        return decoded_bits[:self.K]

    def _updateLLRMap(self, L, B, lambda_, phi):
        """
        更新LLR映射
        对应MATLAB的updateLLRMap.m
        """
        if lambda_ == 0:
            return

        psi = phi // 2

        if phi % 2 == 0:
            self._updateLLRMap(L, B, lambda_ - 1, psi)

        n = self.n
        for omega in range(2 ** (n - lambda_)):
            if phi % 2 == 0:
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)
                idx3 = phi + omega * 2 ** lambda_

                # 修复索引
                col_idx = n - lambda_  # 原本是 n+1-lambda_
                col_idx1 = n - lambda_ + 1  # 原本是 n+2-lambda_

                L[idx3, col_idx] = self.fFunction(
                    L[idx1, col_idx1],
                    L[idx2, col_idx1] + B[phi + 1 + omega * 2 ** lambda_, col_idx]
                )
            else:
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)
                idx3 = phi + omega * 2 ** lambda_

                col_idx = n - lambda_
                col_idx1 = n - lambda_ + 1

                L[idx3, col_idx] = (
                        L[idx2, col_idx1] +
                        self.fFunction(
                            L[idx1, col_idx1],
                            B[phi - 1 + omega * 2 ** lambda_, col_idx]
                        )
                )

    def _updateBitMap(self, L, B, lambda_, phi):
        """
        更新比特映射
        对应MATLAB的updateBitMap.m
        """
        psi = phi // 2

        if phi % 2 != 0:
            n = self.n
            for omega in range(2 ** (n - lambda_)):
                idx1 = psi + 2 * omega * 2 ** (lambda_ - 1)
                idx2 = psi + (2 * omega + 1) * 2 ** (lambda_ - 1)

                col_idx = n - lambda_
                col_idx1 = n - lambda_ + 1

                B[idx1, col_idx1] = self.fFunction(
                    B[phi - 1 + omega * 2 ** lambda_, col_idx],
                    B[phi + omega * 2 ** lambda_, col_idx] + L[idx2, col_idx1]
                )

                B[idx2, col_idx1] = (
                        B[phi + omega * 2 ** lambda_, col_idx] +
                        self.fFunction(
                            B[phi - 1 + omega * 2 ** lambda_, col_idx],
                            L[idx1, col_idx1]
                        )
                )

            if psi % 2 != 0:
                self._updateBitMap(L, B, lambda_ - 1, psi)

    # ===================== 统一接口 =====================

    def decode(self, llr, method='sc', **kwargs):
        """
        通用解码接口

        参数:
            llr: 对数似然比
            method: 解码方法 ('sc', 'scl', 'bp', 'scan')
            **kwargs: 方法特定参数
                - list_size: SCL列表大小
                - max_iter: BP最大迭代次数
                - scan_iter: SCAN迭代次数

        返回:
            decoded_bits: 解码后的信息比特
        """
        if method.lower() == 'sc':
            return self.polar_SC_decode(llr)
        elif method.lower() == 'scl':
            list_size = kwargs.get('list_size', self.list_size)
            is_crc_check = kwargs.get('is_crc_check', True)
            return self.polar_SCL_decode(llr, list_size, is_crc_check)
        elif method.lower() == 'bp':
            max_iter = kwargs.get('max_iter', self.max_iter)
            return self.polar_BP_decode(llr, max_iter)
        elif method.lower() == 'scan':
            scan_iter = kwargs.get('scan_iter', self.scan_iter)
            return self.polar_SCAN_decode(llr, scan_iter)
        else:
            raise ValueError(f"不支持的解码方法: {method}")