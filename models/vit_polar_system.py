# vit_polar_system.py
"""
实现标准通信接收流程的ViT+Polar接收端解调系统 - 完整版
流程：接收图像 → ViT特征提取 → 特征到符号概率 → 符号概率到比特LLR → Polar解码 → 信息比特
"""

import torch
import torch.nn as nn
import numpy as np
from .polar_codes import PolarEncoderNew, PolarDecoderNew, PolarSystemNew, PolarConfig
from .vit_oam import OAM_ViT
import torch.nn.functional as F
import time


class ViT_Polar_Demodulator_Complete(nn.Module):
    """
    符合标准通信接收流程的ViT+Polar解调器（完整版）
    支持多种Polar译码算法
    """

    def __init__(self, num_classes=16, polar_N=1024, polar_K=512,
                 image_size=224, decoding_method='scl', config=None,
                 list_size=16, use_crc=True, crc_size=16):
        """
        初始化完整版ViT+Polar解调器

        参数:
            num_classes: 符号类别数 (16个OAM模式)
            polar_N: Polar码码长
            polar_K: Polar码信息位长度
            image_size: 输入图像尺寸
            decoding_method: 译码方法 ('sc', 'scl', 'bp', 'scan')
            config: 训练配置
            list_size: SCL列表大小
            use_crc: 是否使用CRC
            crc_size: CRC校验位大小
        """
        super().__init__()
        self.config = config

        # 验证参数
        self._validate_parameters(num_classes, polar_N, polar_K, image_size, decoding_method)

        # ViT模型 - 用于特征提取
        self.vit = OAM_ViT(
            image_size=image_size,
            patch_size=16,
            in_channels=1,
            num_classes=num_classes,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            dropout=0.1
        )

        # 添加一个特征到符号概率的转换层
        self.feature_dim = 768  # ViT的embed_dim
        self.symbol_proj = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

        # 添加信道状态信息(CSI)估计器
        self.csi_estimator = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 输出0-1的信道质量估计
        )

        # Polar码解码器配置
        if config and hasattr(config, 'POLAR_CONFIG'):
            polar_config = PolarConfig(
                N=polar_N,
                K=polar_K,
                design='ga',
                design_snr_db=config.POLAR_CONFIG.get('design_snr_db', 1.0),
                list_size=config.POLAR_CONFIG.get('list_size', list_size),
                use_scl=(decoding_method == 'scl'),
                use_crc=config.POLAR_CONFIG.get('use_crc', use_crc),
                crc_size=config.POLAR_CONFIG.get('crc_size', crc_size)
            )
        else:
            polar_config = PolarConfig(
                N=polar_N,
                K=polar_K,
                design='ga',
                design_snr_db=1.0,
                list_size=list_size,
                use_scl=(decoding_method == 'scl'),
                use_crc=use_crc,
                crc_size=crc_size
            )

        # Polar码系统
        self.polar_system = PolarSystemNew(polar_config)
        self.polar_decoder = self.polar_system.decoder

        # 系统参数
        self.num_classes = num_classes
        self.info_bits_per_symbol = int(np.log2(num_classes))  # 4 bits per symbol
        self.polar_N = polar_N
        self.polar_K = polar_K
        self.decoding_method = decoding_method
        self.list_size = list_size
        self.use_crc = use_crc

        # 符号到比特的映射表（格雷码映射，减少相邻符号的比特错误）
        # 16个符号 -> 4比特格雷码
        self.gray_code = {
            0: [0, 0, 0, 0], 1: [0, 0, 0, 1], 2: [0, 0, 1, 1], 3: [0, 0, 1, 0],
            4: [0, 1, 1, 0], 5: [0, 1, 1, 1], 6: [0, 1, 0, 1], 7: [0, 1, 0, 0],
            8: [1, 1, 0, 0], 9: [1, 1, 0, 1], 10: [1, 1, 1, 1], 11: [1, 1, 1, 0],
            12: [1, 0, 1, 0], 13: [1, 0, 1, 1], 14: [1, 0, 0, 1], 15: [1, 0, 0, 0]
        }

        # 反向映射：比特到符号
        self.reverse_gray_code = {}
        for symbol, bits in self.gray_code.items():
            bit_tuple = tuple(bits)
            self.reverse_gray_code[bit_tuple] = symbol

        # 计算需要的符号数
        self.required_symbols = self._calculate_required_symbols()

        # 性能统计
        self.stats = {
            'total_symbols': 0,
            'correct_symbols': 0,
            'total_bits': 0,
            'correct_bits': 0,
            'decoding_times': [],
            'crc_success_rate': 0,
            'crc_checks': 0
        }

        print(f"初始化完整ViT+Polar解调器:")
        print(f"  - Polar码: N={polar_N}, K={polar_K}, 码率={polar_K / polar_N:.3f}")
        print(f"  - 译码方法: {decoding_method.upper()}")
        print(f"  - 列表大小: {list_size}")
        print(f"  - 使用CRC: {'是' if use_crc else '否'}")
        print(f"  - 使用格雷码映射")
        print(f"  - 所需符号数: {self.required_symbols}")

    def _validate_parameters(self, num_classes, polar_N, polar_K, image_size, decoding_method):
        """验证参数合理性"""
        if not (num_classes > 0 and (num_classes & (num_classes - 1)) == 0):
            raise ValueError(f"符号类别数必须是2的幂，得到{num_classes}")

        if polar_N <= 0:
            raise ValueError(f"Polar码长N必须为正数，得到{polar_N}")

        if polar_K <= 0 or polar_K > polar_N:
            raise ValueError(f"信息位K必须在(0, N]范围内，得到K={polar_K}, N={polar_N}")

        if image_size <= 0:
            raise ValueError(f"图像尺寸必须为正数，得到{image_size}")

        valid_methods = ['sc', 'scl', 'bp', 'scan']
        if decoding_method.lower() not in valid_methods:
            raise ValueError(f"译码方法必须是{valid_methods}之一，得到{decoding_method}")

    def _calculate_required_symbols(self):
        """计算解码一个Polar码块所需的符号数"""
        bits_per_symbol = self.info_bits_per_symbol
        required_symbols = int(np.ceil(self.polar_N / bits_per_symbol))
        return required_symbols

    def extract_vit_features(self, x):
        """提取ViT的CLS token特征"""
        # 通过ViT的patch embedding和transformer
        x = self.vit.patch_embed(x)
        x = self.vit.transformer(x)
        x = self.vit.norm(x)

        # 提取CLS token特征
        cls_features = x[:, 0]  # [batch_size, embed_dim]
        return cls_features

    def calculate_symbol_probabilities(self, features):
        """计算符号概率"""
        # 【修复】直接使用ViT训练好的分类器，而不是未训练的symbol_proj
        # symbol_logits = self.symbol_proj(features)  # [batch_size, num_classes]
        
        # 使用ViT自带的分类器（已训练好）
        symbol_logits = self.vit.classifier(features)  # [batch_size, num_classes]

        # 转换为概率
        symbol_probs = F.softmax(symbol_logits, dim=1)  # [batch_size, num_classes]
        return symbol_probs

    def estimate_channel_state(self, features):
        """估计信道状态信息"""
        csi = self.csi_estimator(features)  # [batch_size, 1]
        return csi

    def calculate_bit_llrs_from_symbol_probs(self, symbol_probs, csi=None):
        """增强的比特LLR计算，考虑信道状态信息"""
        batch_size = symbol_probs.shape[0]
        num_bits = self.info_bits_per_symbol

        # 使用log softmax获得更稳定的数值
        symbol_logits = torch.log(torch.clamp(symbol_probs, min=1e-10, max=1.0))

        bit_llrs = torch.zeros((batch_size, num_bits), device=symbol_probs.device)

        for bit_idx in range(num_bits):
            symbols_bit_0 = [s for s, bits in self.gray_code.items() if bits[bit_idx] == 0]
            symbols_bit_1 = [s for s, bits in self.gray_code.items() if bits[bit_idx] == 1]

            # 使用log-sum-exp技巧计算对数概率
            log_prob_bit_0 = torch.logsumexp(symbol_logits[:, symbols_bit_0], dim=1)
            log_prob_bit_1 = torch.logsumexp(symbol_logits[:, symbols_bit_1], dim=1)

            # LLR = log(P(b=0)) - log(P(b=1)) = log(P(b=0)/P(b=1))
            llr = log_prob_bit_0 - log_prob_bit_1

            # 根据信道状态信息调整LLR置信度
            if csi is not None:
                # CSI值越大表示信道越好，应该给LLR更高的置信度
                # 更温和的缩放，避免溢出
                confidence = 1.0 + 2.0 * csi.squeeze()  # 在1-3之间缩放
                llr = llr * confidence

            # 限制范围避免极端值
            llr = torch.clamp(llr, -15, 15)  # 更保守的范围

            bit_llrs[:, bit_idx] = llr

        return bit_llrs

    def demodulate_single_image(self, image):
        """
        解调单个图像
        返回：比特LLR [4], 预测符号, 置信度, CSI估计
        """
        # 确保输入有正确的维度
        if image.dim() == 3:
            image = image.unsqueeze(0)

        # 提取特征
        features = self.extract_vit_features(image)

        # 估计信道状态
        csi = self.estimate_channel_state(features)

        # 计算符号概率
        symbol_probs = self.calculate_symbol_probabilities(features)

        # 计算比特LLR（考虑CSI）
        bit_llrs = self.calculate_bit_llrs_from_symbol_probs(symbol_probs, csi)

        # 获取硬判决符号（用于评估）
        symbol_probs_np = symbol_probs.detach().cpu().numpy()[0]
        predicted_symbol = np.argmax(symbol_probs_np)
        confidence = np.max(symbol_probs_np)
        csi_value = csi.item() if csi.numel() == 1 else csi.mean().item()

        return bit_llrs[0], predicted_symbol, confidence, csi_value

    def demodulate_block(self, images, return_llr=False, return_stats=False):
        """
        解调一个完整的Polar码块

        参数:
            images: 输入图像 [num_symbols, 1, H, W]
            return_llr: 是否返回LLR
            return_stats: 是否返回统计信息

        返回:
            decoded_bits: 解码后的信息比特
            llr_np: LLR向量 (如果return_llr=True)
            stats: 统计信息 (如果return_stats=True)
        """
        num_symbols = images.shape[0]
        bits_per_symbol = self.info_bits_per_symbol

        # 计算总共需要的比特数
        total_bits_needed = self.polar_N

        # 收集所有图像的比特LLR
        all_llrs = []
        all_csi = []
        start_time = time.time()

        # 处理每个图像
        for i in range(min(num_symbols, self.required_symbols)):
            bit_llrs, _, _, csi = self.demodulate_single_image(images[i])
            # 将每个符号的4比特LLR展平
            all_llrs.append(bit_llrs.flatten())
            all_csi.append(csi)

        # 合并LLR
        if len(all_llrs) > 0:
            # 将所有LLR拼接成一个长向量
            combined_llrs = torch.cat(all_llrs, dim=0)  # [num_symbols*4]

            # 计算平均CSI
            avg_csi = np.mean(all_csi) if all_csi else 0.5

            # 如果LLR数量不够，用冻结比特的LLR填充（大正值表示比特0）
            if combined_llrs.shape[0] < total_bits_needed:
                padding = torch.full((total_bits_needed - combined_llrs.shape[0],),
                                     30.0,  # 大正值表示冻结比特为0
                                     device=combined_llrs.device)
                combined_llrs = torch.cat([combined_llrs, padding])

            # 确保长度正确
            combined_llrs = combined_llrs[:total_bits_needed]

            # 转换为numpy数组供Polar解码器使用
            llr_np = combined_llrs.detach().cpu().numpy()
        else:
            # 没有输入图像，返回全零
            llr_np = np.zeros(total_bits_needed, dtype=np.float32)
            avg_csi = 0.5

        # Polar解码
        decode_start = time.time()

        try:
            if self.decoding_method == 'scl':
                decoded_bits = self.polar_decoder.decode(
                    llr_np,
                    method='scl',
                    list_size=self.list_size
                )
            elif self.decoding_method == 'bp':
                decoded_bits = self.polar_decoder.decode(
                    llr_np,
                    method='bp',
                    max_iter=40
                )
            elif self.decoding_method == 'scan':
                decoded_bits = self.polar_decoder.decode(
                    llr_np,
                    method='scan',
                    scan_iter=4
                )
            else:  # 'sc'
                decoded_bits = self.polar_decoder.decode(llr_np, method='sc')
        except Exception as e:
            print(f"Polar解码失败: {e}")
            # 返回全零作为后备
            decoded_bits = np.zeros(self.polar_K, dtype=np.int)

        decode_time = time.time() - decode_start
        total_time = time.time() - start_time

        # 更新统计信息
        self.stats['decoding_times'].append(decode_time)

        # 准备返回结果
        results = [decoded_bits]

        if return_llr:
            results.append(llr_np)

        if return_stats:
            stats = {
                'avg_csi': avg_csi,
                'decode_time': decode_time,
                'total_time': total_time,
                'num_symbols': min(num_symbols, self.required_symbols),
                'method': self.decoding_method
            }
            results.append(stats)

        return results[0] if len(results) == 1 else tuple(results)

    def demodulate_with_adaptive_strategy(self, images, adaptive_threshold=0.3):
        """
        自适应解调：根据信道状态选择不同的译码策略

        参数:
            images: 输入图像
            adaptive_threshold: CSI阈值，低于此值使用更强壮的译码

        返回:
            decoded_bits: 解码后的信息比特
        """
        num_symbols = images.shape[0]

        # 首先估计信道状态（使用前几个样本）
        csi_values = []
        sample_size = min(num_symbols, 10)
        for i in range(sample_size):
            _, _, _, csi = self.demodulate_single_image(images[i])
            csi_values.append(csi)

        avg_csi = np.mean(csi_values) if csi_values else 0.5

        # 根据CSI选择译码策略
        original_method = self.decoding_method

        try:
            if avg_csi < adaptive_threshold:
                # 信道较差，使用更强的译码（SCL）
                print(f"信道较差 (CSI={avg_csi:.3f})，使用SCL译码")
                self.decoding_method = 'scl'
                decoded_bits = self.demodulate_block(images)
            else:
                # 信道较好，使用当前方法
                print(f"信道较好 (CSI={avg_csi:.3f})，使用{original_method}译码")
                decoded_bits = self.demodulate_block(images)
        finally:
            # 确保恢复原始方法
            self.decoding_method = original_method

        return decoded_bits

    def forward(self, x, mode='demodulate', **kwargs):
        """
        前向传播

        参数:
            x: 输入图像 [batch_size, 1, H, W]
            mode: 运行模式
                'llr' - 返回比特LLR
                'demodulate' - 返回解码比特
                'classification' - 返回符号分类结果
                'adaptive' - 自适应解调
            **kwargs: 额外参数

        返回:
            根据mode返回不同结果
        """
        # 确保输入维度正确
        if x.dim() == 3:
            x = x.unsqueeze(0)

        if mode == 'llr':
            # 返回比特LLR
            features = self.extract_vit_features(x)
            csi = self.estimate_channel_state(features)
            symbol_probs = self.calculate_symbol_probabilities(features)
            bit_llrs = self.calculate_bit_llrs_from_symbol_probs(symbol_probs, csi)
            return bit_llrs

        elif mode == 'demodulate':
            # 完整解调
            return_llr = kwargs.get('return_llr', False)
            return_stats = kwargs.get('return_stats', False)
            return self.demodulate_block(x, return_llr, return_stats)

        elif mode == 'adaptive':
            # 自适应解调
            threshold = kwargs.get('threshold', 0.3)
            return self.demodulate_with_adaptive_strategy(x, threshold)

        elif mode == 'classification':
            # 传统分类模式
            class_logits, confidence_scores = self.vit(x)
            return class_logits, confidence_scores

        else:
            raise ValueError(f"不支持的模式: {mode}")

    def calculate_ber_ser(self, bit_llrs, true_symbols):
        """
        从比特LLR计算误码率和符号错误率

        参数:
            bit_llrs: 比特LLR [batch_size, 4]
            true_symbols: 真实符号标签 [batch_size]

        返回: BER, SER, 符号准确率
        """
        batch_size = bit_llrs.shape[0]

        # 确保true_symbols是张量
        if isinstance(true_symbols, np.ndarray):
            true_symbols = torch.from_numpy(true_symbols).to(bit_llrs.device)

        # 硬判决：LLR > 0 -> 比特0，否则比特1
        bit_decisions = (bit_llrs > 0).int()  # [batch_size, 4]

        total_bits = 0
        error_bits = 0
        total_symbols = min(batch_size, len(true_symbols))
        error_symbols = 0

        for i in range(total_symbols):
            true_symbol = true_symbols[i].item()

            # 获取真实符号的比特表示
            if true_symbol in self.gray_code:
                true_bits = torch.tensor(self.gray_code[true_symbol],
                                         dtype=torch.int, device=bit_llrs.device)
            else:
                # 如果符号超出范围，跳过
                continue

            # 获取预测的比特
            pred_bits = bit_decisions[i]

            # 比较比特错误
            bit_errors = torch.sum(true_bits != pred_bits).item()
            error_bits += bit_errors

            # 比较符号错误
            # 从预测比特恢复符号（查找最接近的格雷码）
            pred_bits_list = pred_bits.cpu().numpy().tolist()
            pred_symbol = self._bits_to_symbol(pred_bits_list)

            if pred_symbol != true_symbol:
                error_symbols += 1

            total_bits += 4

        ber = error_bits / total_bits if total_bits > 0 else 0.0
        ser = error_symbols / total_symbols if total_symbols > 0 else 0.0
        symbol_accuracy = 1.0 - ser

        return ber, ser, symbol_accuracy

    def _bits_to_symbol(self, bits):
        """将比特列表转换为符号（使用最接近的格雷码）"""
        # 首先尝试精确匹配
        bit_tuple = tuple(bits)
        if bit_tuple in self.reverse_gray_code:
            return self.reverse_gray_code[bit_tuple]

        # 如果没有精确匹配，找到汉明距离最小的符号
        min_distance = float('inf')
        best_symbol = 0

        for symbol, symbol_bits in self.gray_code.items():
            distance = sum([1 for b1, b2 in zip(bits, symbol_bits) if b1 != b2])
            if distance < min_distance:
                min_distance = distance
                best_symbol = symbol

        return best_symbol

    def evaluate_performance(self, images, true_symbols, true_bits=None):
        """
        评估系统性能

        参数:
            images: 输入图像
            true_symbols: 真实符号标签
            true_bits: 真实比特序列 (可选)

        返回: 性能指标字典
        """
        batch_size = images.shape[0]
        print(f"开始性能评估，样本数: {batch_size}")

        # 获取比特LLR
        bit_llrs = self(images, mode='llr')

        # 确保维度正确
        if bit_llrs.dim() == 3:
            bit_llrs = bit_llrs.squeeze(1)
        elif bit_llrs.dim() == 1:
            bit_llrs = bit_llrs.view(-1, 4)

        # 计算BER和SER
        ber, ser, symbol_accuracy = self.calculate_ber_ser(bit_llrs, true_symbols)

        # 进行完整解调
        results = self(images, mode='demodulate',
                       return_llr=True, return_stats=True)

        # 处理返回结果
        if len(results) == 3:
            decoded_bits, llr_np, stats = results
        elif len(results) == 2:
            decoded_bits, llr_np = results
            stats = {}
        else:
            decoded_bits = results[0]
            llr_np = None
            stats = {}

        # 如果有真实比特，计算Polar解码后的BER
        polar_ber = None
        if true_bits is not None:
            # 确保长度一致
            if hasattr(true_bits, '__len__'):
                min_len = min(len(decoded_bits), len(true_bits))
                errors = np.sum(decoded_bits[:min_len] != true_bits[:min_len])
                polar_ber = errors / min_len if min_len > 0 else 0.0

        # 收集性能指标
        performance = {
            'symbol_error_rate': ser,
            'bit_error_rate': ber,
            'symbol_accuracy': symbol_accuracy * 100,  # 百分比
            'polar_bit_error_rate': polar_ber,
            'avg_csi': stats.get('avg_csi', 0.5),
            'avg_decode_time': np.mean(self.stats['decoding_times']) if self.stats['decoding_times'] else 0,
            'decoding_method': self.decoding_method,
            'list_size': self.list_size,
            'use_crc': self.use_crc
        }

        # 打印结果
        print(f"\n性能评估结果:")
        print(f"  符号错误率 (SER): {ser:.6f}")
        print(f"  比特错误率 (BER): {ber:.6f}")
        print(f"  符号准确率: {symbol_accuracy * 100:.2f}%")
        if polar_ber is not None:
            print(f"  Polar解码后BER: {polar_ber:.6f}")
        print(f"  平均CSI: {performance['avg_csi']:.3f}")
        print(f"  平均解码时间: {performance['avg_decode_time'] * 1000:.2f} ms")
        print(f"  译码方法: {self.decoding_method}")

        return performance

    def load_vit_weights(self, state_dict):
        """加载预训练的ViT权重"""
        # 加载ViT的权重
        vit_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('vit.'):
                new_key = key[4:]  # 移除'vit.'前缀
                vit_state_dict[new_key] = value

        try:
            self.vit.load_state_dict(vit_state_dict, strict=True)
            print("✅ ViT权重加载成功")
        except Exception as e:
            print(f"❌ ViT权重加载失败: {e}")
            try:
                self.vit.load_state_dict(vit_state_dict, strict=False)
                print("✅ ViT权重加载成功（非严格模式）")
            except Exception as e2:
                print(f"❌ 所有加载方法都失败: {e2}")

    def load_full_weights(self, checkpoint_path):
        """加载完整模型权重"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            if 'model_state_dict' in checkpoint:
                self.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ 完整模型权重加载成功: {checkpoint_path}")

                # 加载其他信息
                if 'performance' in checkpoint:
                    print(f"  最佳性能: {checkpoint['performance']}")
                if 'epoch' in checkpoint:
                    print(f"  训练轮次: {checkpoint['epoch']}")
            else:
                self.load_state_dict(checkpoint)
                print(f"✅ 模型权重加载成功（旧格式）: {checkpoint_path}")
        except Exception as e:
            print(f"❌ 权重加载失败: {e}")

    def get_stats_summary(self):
        """获取统计信息摘要"""
        if not self.stats['decoding_times']:
            return {}

        return {
            'total_symbols': self.stats['total_symbols'],
            'correct_symbols': self.stats['correct_symbols'],
            'symbol_accuracy': self.stats['correct_symbols'] / self.stats['total_symbols']
            if self.stats['total_symbols'] > 0 else 0,
            'avg_decode_time': np.mean(self.stats['decoding_times']),
            'std_decode_time': np.std(self.stats['decoding_times']),
            'min_decode_time': np.min(self.stats['decoding_times']),
            'max_decode_time': np.max(self.stats['decoding_times']),
            'crc_success_rate': self.stats['crc_success_rate'] / self.stats['crc_checks']
            if self.stats['crc_checks'] > 0 else 0
        }

    def reset_stats(self):
        """重置统计信息"""
        self.stats = {
            'total_symbols': 0,
            'correct_symbols': 0,
            'total_bits': 0,
            'correct_bits': 0,
            'decoding_times': [],
            'crc_success_rate': 0,
            'crc_checks': 0
        }


# 为了向后兼容，同时提供两个类名
ViT_Polar_System = ViT_Polar_Demodulator_Complete
ViT_Polar_Demodulator = ViT_Polar_Demodulator_Complete