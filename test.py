# -*- coding: utf-8 -*-
"""
基于ViT+Polar的OAM光通信系统误码率测试脚本
- 针对不同传输距离进行测试
- 支持四种Polar译码算法（SC, SCL, BP, SCAN）
- 增加纯ViT解调误码率测试
- 距离提取逻辑，从"750Z"中提取750米
- 新增：400次蒙特卡洛仿真、ABER计算、Wilson 95%置信区间
- 优化：ViT批处理推理（Batch Inference），速度提升10-50倍
- 修复：小批量推理（Mini-Batch），防止6GB显存溢出
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time
import json
import re
from torchvision import transforms
from PIL import Image
import sys
from collections import defaultdict
import math

# 添加下面这两行
sys.path.append(str(Path(__file__).parent))

from models.vit_oam import OAM_ViT
from models.polar_encoder import PolarEncoder
from models.polar_decoder import PolarDecoderComplete


class DistanceBasedBEREvaluation:
    """基于传输距离的误码率评估系统"""

    def __init__(self, vit_model_path='saved_models/best_vit_model.pth',
                 data_dir='train'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_dir = data_dir

        print("=" * 70)
        print("初始化基于传输距离的误码率评估系统 (批处理加速+防OOM版)")
        print("=" * 70)
        # 加载ViT模型
        self.vit = OAM_ViT(num_classes=16, in_channels=1).to(self.device)
        checkpoint = torch.load(vit_model_path, map_location=self.device, weights_only=False)

        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('vit.'):
                new_state_dict[k[4:]] = v
            else:
                new_state_dict[k] = v

        self.vit.load_state_dict(new_state_dict)
        self.vit.eval()
        print(f"✓ ViT模型加载完成 (设备: {self.device})")

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        # 加载测试图像并按距离分组
        self.test_images_by_distance = self._load_images_by_distance()
        print(f"✓ 测试图像加载完成，共找到 {len(self.test_images_by_distance)} 个传输距离")

        # 打印距离分布统计
        self._print_distance_stats()

        # 蒙特卡洛仿真配置 (优化版：平衡统计效力与速度)
        self.monte_carlo_repeats = 100  # 100次独立重复足够计算方差
        self.z_alpha = 1.96  # 95%置信区间的z值

    def extract_distance_from_filename(self, filename):
        """从文件名中提取传输距离"""
        # 从类似"13CN_750Z_15m_77.jpg"中提取距离
        pattern = r'_(\d+)Z_'
        match = re.search(pattern, str(filename))
        if match:
            return int(match.group(1))

        pattern2 = r'(\d+)m_'
        match2 = re.search(pattern2, str(filename))
        if match2:
            return int(match2.group(1))
        return 0

    def extract_symbol_from_filename(self, filename):
        """从文件名中提取符号（模态）"""
        pattern = r'_(\d+)m_'
        match = re.search(pattern, str(filename))
        if match:
            return int(match.group(1))
        return 0

    def _load_images_by_distance(self):
        """按传输距离加载所有测试图像"""
        images_by_distance = defaultdict(lambda: defaultdict(list))

        total_images = 0
        for symbol in range(16):
            symbol_dir = Path(f'{self.data_dir}/{symbol:04b}')
            if not symbol_dir.exists():
                print(f"警告: 符号目录 {symbol_dir} 不存在")
                continue

            image_files = list(symbol_dir.glob('*.jpg'))
            for img_path in image_files:
                distance = self.extract_distance_from_filename(img_path.name)
                file_symbol = self.extract_symbol_from_filename(img_path.name)
                images_by_distance[distance][symbol].append(img_path)
                total_images += 1

        print(f"总图像数: {total_images}")
        return dict(images_by_distance)

    def _print_distance_stats(self):
        """打印距离分布统计信息"""
        print("\n数据集距离分布统计:")
        print("-" * 80)
        print(f"{'距离(m)':<10} {'图像总数':<10} {'完整符号数':<12} {'每个符号平均图像数':<20}")
        print("-" * 80)

        complete_distances = []
        for distance in sorted(self.test_images_by_distance.keys()):
            total_imgs = sum(len(imgs) for imgs in self.test_images_by_distance[distance].values())
            symbols_with_data = len(self.test_images_by_distance[distance])
            avg_imgs_per_symbol = total_imgs / symbols_with_data if symbols_with_data > 0 else 0

            print(f"{distance:<10} {total_imgs:<10} {symbols_with_data:<12} {avg_imgs_per_symbol:<20.2f}")

            if symbols_with_data == 16:
                complete_distances.append(distance)

        print("-" * 80)

        if complete_distances:
            print(f"\n完整距离列表 (16个符号都有数据): {sorted(complete_distances)}")
        else:
            print("\n警告: 没有找到完整的距离（所有16个符号都有数据）")

        return complete_distances

    def load_image(self, img_path):
        """加载并预处理图像（单张，保留用于兼容）"""
        img = Image.open(img_path)
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        return img_tensor

    def classify_image(self, img_tensor):
        """对图像进行分类，返回概率分布（单张，保留用于兼容）"""
        with torch.no_grad():
            class_logits, _ = self.vit(img_tensor)
            probs = F.softmax(class_logits, dim=1).squeeze().cpu().numpy()
        return probs

    # ================== 【核心修复】小批量推理函数（防显存溢出） ==================
    def classify_images_batch(self, img_paths, mini_batch_size=8):
        """
        【核心提速+防OOM】小批量加载图像并进行ViT推理
        :param img_paths: 图像路径列表
        :param mini_batch_size: 小批次大小 (显存6G建议8或16)
        :return: 形状为 [batch_size, 16] 的概率数组
        """
        if not img_paths:
            return np.array([])

        all_probs = []
        total_imgs = len(img_paths)

        # 循环处理小Batch
        for i in range(0, total_imgs, mini_batch_size):
            # 1. 取出当前小Batch的路径
            batch_paths = img_paths[i: i + mini_batch_size]

            # 2. 加载这一小Batch的图片
            batch_tensors = []
            for p in batch_paths:
                try:
                    img = Image.open(p)
                    img_tensor = self.transform(img).unsqueeze(0)
                    batch_tensors.append(img_tensor)
                except Exception as e:
                    # 如果图片坏了，补一个零张量
                    batch_tensors.append(torch.zeros(1, 1, 224, 224))

            if not batch_tensors:
                continue

            # 3. 拼成Tensor并推理
            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)

            with torch.no_grad():  # 强制不计算梯度，省显存
                class_logits, _ = self.vit(batch_tensor)
                probs = F.softmax(class_logits, dim=1).cpu().numpy()

            all_probs.append(probs)

            # 4. 【重要】清理显存碎片
            del batch_tensor, class_logits
            torch.cuda.empty_cache()

        # 把所有小Batch的结果拼起来
        if all_probs:
            return np.vstack(all_probs)
        else:
            return np.array([])

    # =========================================================================

    def symbol_to_bits(self, symbol, num_bits=4):
        """将符号转换为比特数组"""
        return np.array([(symbol >> (num_bits - 1 - i)) & 1 for i in range(num_bits)])

    def bits_to_symbol(self, bits):
        """将比特数组转换为符号"""
        symbol = 0
        for bit in bits:
            symbol = (symbol << 1) | int(bit)
        return symbol

    def calculate_llr(self, probs):
        """计算比特的对数似然比(LLR)"""
        llr_bits = []
        for bit_pos in range(4):
            p_bit_1 = 0.0
            p_bit_0 = 0.0

            for s in range(16):
                s_bits = self.symbol_to_bits(s)
                if s_bits[bit_pos] == 1:
                    p_bit_1 += probs[s]
                else:
                    p_bit_0 += probs[s]

            eps = 1e-10
            p_bit_1 = max(p_bit_1, eps)
            p_bit_0 = max(p_bit_0, eps)
            llr = -np.log(p_bit_1 / p_bit_0)
            llr_bits.append(llr)

        return np.array(llr_bits)

    def calculate_wilson_ci(self, ber, n):
        """
        计算Wilson 95%置信区间
        :param ber: 误码率
        :param n: 总传输比特数
        :return: (lower_bound, upper_bound)
        """
        if n == 0:
            return (0.0, 0.0)

        z = self.z_alpha
        p = ber

        # Wilson得分区间公式
        denominator = 1 + z ** 2 / n
        center = (p + z ** 2 / (2 * n)) / denominator
        margin = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / denominator

        lower_bound = max(0.0, center - margin)
        upper_bound = min(1.0, center + margin)

        return (lower_bound, upper_bound)

    def test_vit_only_at_distance(self, distance, N=32, K=16, num_tests=500,
                                  skip_if_incomplete=True, use_monte_carlo=True):
        """
        测试纯ViT解调性能（无Polar编码）
        优化：使用批处理ViT推理
        """
        if distance not in self.test_images_by_distance:
            print(f"⚠ 距离 {distance}m 没有数据，跳过测试")
            return None

        distance_images = self.test_images_by_distance[distance]
        symbols_available = len(distance_images)

        if skip_if_incomplete and symbols_available < 16:
            print(f"⚠ 距离 {distance}m 只有 {symbols_available} 个符号（需要16个），跳过测试")
            return None

        # 蒙特卡洛仿真配置
        num_repeats = self.monte_carlo_repeats if use_monte_carlo else 1
        total_monte_carlo_bits = 0
        total_monte_carlo_errors = 0
        monte_carlo_results = []

        start_time = time.time()

        # 蒙特卡洛循环
        for mc_idx in range(num_repeats):
            np.random.seed(42 + mc_idx)
            total_bits = 0
            error_bits = 0

            # 【优化】预先生成所有测试数据，一次性选图
            all_symbols_this_mc = []
            all_img_paths_this_mc = []

            # 1. 先把这一轮MC所有需要的图片路径选好
            for test_idx in range(num_tests):
                info_bits = np.random.randint(0, 2, K)
                padded_K = ((K + 3) // 4) * 4
                # 生成符号
                for i in range(0, padded_K, 4):
                    symbol = np.random.randint(0, 16)  # 模拟真实发送的符号
                    if symbol in distance_images and len(distance_images[symbol]) > 0:
                        img_path = np.random.choice(distance_images[symbol])
                        all_symbols_this_mc.append(symbol)
                        all_img_paths_this_mc.append(img_path)

            # 2. 【核心】一次性跑完所有图片 (使用小批量)
            if all_img_paths_this_mc:
                # 注意这里调用了新的防OOM函数，显存小就把8改得更小
                batch_probs = self.classify_images_batch(all_img_paths_this_mc, mini_batch_size=8)

            # 3. 遍历结果统计错误
            if all_symbols_this_mc and len(all_img_paths_this_mc) > 0:
                for i in range(len(all_symbols_this_mc)):
                    true_symbol = all_symbols_this_mc[i]
                    probs = batch_probs[i]
                    pred_symbol = np.argmax(probs)
                    if pred_symbol != true_symbol:
                        error_bits += 4  # 一个符号对应4个bit
                    total_bits += 4

            # 修正total_bits到实际K*num_tests
            if total_bits > 0:
                scale_factor = (K * num_tests) / total_bits
                error_bits = int(error_bits * scale_factor)
                total_bits = K * num_tests
            else:
                total_bits = K * num_tests

            # 累计蒙特卡洛结果
            total_monte_carlo_bits += total_bits
            total_monte_carlo_errors += error_bits
            monte_carlo_results.append({
                'ber': error_bits / total_bits if total_bits > 0 else 0,
                'error_bits': error_bits,
                'total_bits': total_bits
            })

        elapsed = time.time() - start_time

        # 计算ABER (平均误码率)
        aber = total_monte_carlo_errors / total_monte_carlo_bits if total_monte_carlo_bits > 0 else 0
        ci_lower, ci_upper = self.calculate_wilson_ci(aber, total_monte_carlo_bits)

        mer = sum(1 for res in monte_carlo_results if res['ber'] > 0) / len(monte_carlo_results)
        ser = 0.0

        results = {
            'ABER': aber,
            'BER_ci_95': (ci_lower, ci_upper),
            'MER': mer,
            'SER': ser,
            'total_bits': total_monte_carlo_bits,
            'error_bits': total_monte_carlo_errors,
            'error_messages': sum(1 for res in monte_carlo_results if res['ber'] > 0),
            'symbol_errors': 0,
            'total_symbols': total_monte_carlo_bits // 4,
            'time_seconds': elapsed,
            'throughput_bps': total_monte_carlo_bits / elapsed if elapsed > 0 else 0,
            'monte_carlo_repeats': num_repeats,
            'monte_carlo_results': monte_carlo_results
        }

        print(f"\n纯ViT解调结果 @ {distance}m:")
        print(f"  ABER: {aber:.6f} (95% CI: [{ci_lower:.6f}, {ci_upper:.6f}])")
        print(f"  总传输比特数: {total_monte_carlo_bits:.0f}")
        print(f"  耗时: {elapsed:.2f}秒")

        return results

    def test_vit_polar_at_distance(self, distance, N=32, K=16, num_tests=500,
                                   decoders=None, skip_if_incomplete=True, use_monte_carlo=True):
        """
        测试ViT+Polar系统性能
        【核心优化】使用批处理ViT推理
        """
        if distance not in self.test_images_by_distance:
            print(f"⚠ 距离 {distance}m 没有数据，跳过测试")
            return None

        distance_images = self.test_images_by_distance[distance]
        symbols_available = len(distance_images)

        if skip_if_incomplete and symbols_available < 16:
            print(f"⚠ 距离 {distance}m 只有 {symbols_available} 个符号（需要16个），跳过测试")
            return None

        # 设置要测试的译码器
        if decoders is None:
            decoders = ['SC', 'SCL', 'BP', 'SCAN']

        decoder_params = {
            'SCL': {'list_size': 8},
            'BP': {'max_iter': 50},
            'SCAN': {'max_iter': 50, 'scan_iter': 4}
        }

        results = {}

        for decoder_type in decoders:
            print(f"\n测试译码器: {decoder_type} @ {distance}m")
            params = decoder_params.get(decoder_type, {})

            # 蒙特卡洛仿真配置
            num_repeats = self.monte_carlo_repeats if use_monte_carlo else 1
            total_monte_carlo_bits = 0
            total_monte_carlo_errors = 0
            monte_carlo_results = []

            start_time = time.time()

            # 初始化编解码器
            encoder = PolarEncoder(N=N, K=K)
            decoder_obj = PolarDecoderComplete(encoder=encoder)

            for mc_idx in range(num_repeats):
                np.random.seed(42 + mc_idx)
                total_bits = 0
                error_bits = 0

                # ================== 【核心优化逻辑开始】 ==================
                # 1. 先跑一遍这轮MC的所有测试，把所有需要的图片路径收集起来
                mc_test_data = []
                all_img_paths_collected = []

                for test_idx in range(num_tests):
                    info_bits = np.random.randint(0, 2, K)
                    coded_bits = encoder.encode(info_bits)

                    # 选图
                    img_paths_this_test = []
                    symbols = []
                    for i in range(0, N, 4):
                        symbol = self.bits_to_symbol(coded_bits[i:i + 4])
                        symbols.append(symbol)
                        if symbol in distance_images and len(distance_images[symbol]) > 0:
                            img_path = np.random.choice(distance_images[symbol])
                            img_paths_this_test.append(img_path)
                        else:
                            img_paths_this_test.append(None)

                    mc_test_data.append((info_bits, coded_bits, symbols, img_paths_this_test))
                    # 过滤掉None，加入总列表
                    for p in img_paths_this_test:
                        if p is not None:
                            all_img_paths_collected.append(p)

                # 2. 【核心】小批量推理所有收集到的图片
                path_to_prob_idx = {}
                if all_img_paths_collected:
                    # 注意这里调用了新的防OOM函数
                    batch_probs = self.classify_images_batch(all_img_paths_collected, mini_batch_size=8)
                    # 建立反向索引
                    for idx, p in enumerate(all_img_paths_collected):
                        path_to_prob_idx[p] = idx

                # 3. 重新遍历测试数据，查表得到probs，进行译码
                for (info_bits, coded_bits, symbols, img_paths_this_test) in mc_test_data:
                    llr_sequence = []
                    prob_idx_local = 0

                    for i, symbol in enumerate(symbols):
                        img_path = img_paths_this_test[i]
                        if img_path is not None:
                            # 查表得到概率
                            idx_in_batch = path_to_prob_idx[img_path]
                            probs = batch_probs[idx_in_batch]
                            llr_bits = self.calculate_llr(probs)
                            llr_sequence.extend(llr_bits)
                        else:
                            llr_sequence.extend(np.random.randn(4) * 0.1)

                    llr_sequence = np.array(llr_sequence)

                    try:
                        if decoder_type == 'SC':
                            decoded = decoder_obj.decode(llr_sequence, method='sc')
                        elif decoder_type == 'SCL':
                            decoded = decoder_obj.decode(llr_sequence, method='scl', list_size=params['list_size'])
                        elif decoder_type == 'BP':
                            decoded = decoder_obj.decode(llr_sequence, method='bp', max_iter=params['max_iter'])
                        elif decoder_type == 'SCAN':
                            decoded = decoder_obj.decode(llr_sequence, method='scan',
                                                         scan_iter=params.get('scan_iter', 4))

                        bit_errors = np.sum(info_bits != decoded)
                        error_bits += bit_errors

                    except Exception as e:
                        error_bits += K

                    total_bits += K
                # ================== 【核心优化逻辑结束】 ==================

                # 累计蒙特卡洛结果
                total_monte_carlo_bits += total_bits
                total_monte_carlo_errors += error_bits
                monte_carlo_results.append({
                    'ber': error_bits / total_bits if total_bits > 0 else 0,
                    'error_bits': error_bits,
                    'total_bits': total_bits
                })

            elapsed = time.time() - start_time

            # 计算ABER和置信区间
            aber = total_monte_carlo_errors / total_monte_carlo_bits if total_monte_carlo_bits > 0 else 0
            ci_lower, ci_upper = self.calculate_wilson_ci(aber, total_monte_carlo_bits)

            mer = sum(1 for res in monte_carlo_results if res['ber'] > 0) / len(monte_carlo_results)

            results[decoder_type] = {
                'ABER': aber,
                'BER_ci_95': (ci_lower, ci_upper),
                'MER': mer,
                'SER': 0.0,
                'total_bits': total_monte_carlo_bits,
                'error_bits': total_monte_carlo_errors,
                'error_messages': sum(1 for res in monte_carlo_results if res['ber'] > 0),
                'symbol_errors': 0,
                'total_symbols': total_monte_carlo_bits // 4,
                'time_seconds': elapsed,
                'throughput_bps': total_monte_carlo_bits / elapsed if elapsed > 0 else 0,
                'monte_carlo_repeats': num_repeats,
                'monte_carlo_results': monte_carlo_results
            }

            print(f"  完成: ABER={aber:.6f} (95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]), 耗时={elapsed:.2f}s")

        return results

    def evaluate_multiple_distances(self, distances=None, N=32, K=16, num_tests=500,
                                    decoders=None, test_mode='both', min_symbols=16, use_monte_carlo=True):
        """
        评估多个传输距离下的性能
        """
        if distances is None:
            complete_distances = []
            for distance in sorted(self.test_images_by_distance.keys()):
                if len(self.test_images_by_distance[distance]) >= min_symbols:
                    complete_distances.append(distance)
            if not complete_distances:
                complete_distances = sorted(self.test_images_by_distance.keys())
            distances = complete_distances

        print(f"\n计划测试的距离: {distances}")
        print(f"测试模式: {test_mode}")
        print(f"批处理加速: 已启用 (小批量防OOM)")

        all_results = {}

        print("\n" + "=" * 80)
        print("开始多距离性能评估")
        print("=" * 80)

        for distance in distances:
            print(f"\n{'=' * 70}")
            print(f"处理距离: {distance}m")
            print(f"{'=' * 70}")

            distance_results = {}

            if test_mode in ['both', 'vit_only']:
                vit_results = self.test_vit_only_at_distance(
                    distance, N, K, num_tests,
                    use_monte_carlo=use_monte_carlo
                )
                if vit_results is not None:
                    distance_results['ViT-only'] = vit_results

            if test_mode in ['both', 'vit_polar']:
                polar_results = self.test_vit_polar_at_distance(
                    distance, N, K, num_tests, decoders,
                    use_monte_carlo=use_monte_carlo
                )
                if polar_results is not None:
                    for decoder, res in polar_results.items():
                        distance_results[decoder] = res

            if distance_results:
                all_results[distance] = distance_results
                print(f"\n💾 距离 {distance}m 测试完成，正在保存当前进度...")
                self._save_distance_results(all_results, N, K, num_tests, test_mode, use_monte_carlo)

        if not all_results:
            print("⚠ 没有成功测试任何距离")
            return None

        self._print_summary_results(all_results, distances, test_mode)
        self._save_distance_results(all_results, N, K, num_tests, test_mode, use_monte_carlo)

        return all_results

    def _print_summary_results(self, all_results, distances, test_mode):
        """打印汇总结果"""
        print("\n" + "=" * 150)
        print("多距离性能评估汇总 (包含95%置信区间)")
        print("=" * 150)

        algorithms = set()
        for distance_results in all_results.values():
            algorithms.update(distance_results.keys())
        algorithms = sorted(list(algorithms))

        header = f"{'距离(m)':<10}"
        for algo in algorithms:
            header += f" {algo:^25}"
        print(header)
        print("-" * 150)

        for distance in sorted(all_results.keys()):
            row = f"{distance:<10}"
            for algo in algorithms:
                if algo in all_results[distance]:
                    aber = all_results[distance][algo]['ABER']
                    ci_lower, ci_upper = all_results[distance][algo]['BER_ci_95']
                    row += f" {aber:>8.2e} [{ci_lower:.2e},{ci_upper:.2e}]"
                else:
                    row += " " * 25
            print(row)

        print("=" * 150)

    def _save_distance_results(self, all_results, N, K, num_tests, test_mode, use_monte_carlo):
        """保存距离评估结果"""
        output_dir = Path('distance_results')
        output_dir.mkdir(exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')

        output_data = {
            'timestamp': timestamp,
            'test_configuration': {
                'N': N, 'K': K, 'code_rate': K / N,
                'num_tests_per_distance': num_tests,
                'monte_carlo_repeats': self.monte_carlo_repeats,
                'distances': sorted(all_results.keys()),
                'test_mode': test_mode
            },
            'results_by_distance': {}
        }

        for distance, results in all_results.items():
            output_data['results_by_distance'][str(distance)] = {}
            for algorithm, res in results.items():
                ci_lower, ci_upper = res['BER_ci_95']
                output_data['results_by_distance'][str(distance)][algorithm] = {
                    'ABER': float(res['ABER']),
                    'BER_ci_95_lower': float(ci_lower),
                    'BER_ci_95_upper': float(ci_upper),
                    'total_bits': int(res['total_bits']),
                    'error_bits': int(res['error_bits']),
                    'time_seconds': float(res['time_seconds'])
                }

        filename = f'distance_evaluation_N{N}_K{K}_tests{num_tests}_mode{test_mode}_mc{self.monte_carlo_repeats}_{timestamp}.json'
        output_file = output_dir / filename

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"✓ 结果已保存: {output_file.name}")


def main():
    """主函数（优化默认参数）"""
    print("=" * 70)
    print("OAM光通信系统误码率测试 (批处理极速+防OOM版)")
    print("=" * 70)

    vit_model_path = 'saved_models/best_vit_model.pth'
    data_dir = 'train'

    evaluator = DistanceBasedBEREvaluation(
        vit_model_path=vit_model_path,
        data_dir=data_dir
    )

    all_distances = sorted(evaluator.test_images_by_distance.keys())

    # 自动筛选完整距离
    complete_distances = []
    for d in all_distances:
        if len(evaluator.test_images_by_distance[d]) == 16:
            complete_distances.append(d)

    if not complete_distances:
        complete_distances = all_distances[:5]

    # 【关键配置】在这里手动设置
    test_distances = [2000]  # 或者手动指定: [1000, 1500, 2000]
    N = 32
    K = 16
    num_tests = 2000  # 【修改】从4000降到2000，进一步减少显存压力
    evaluator.monte_carlo_repeats = 100
    test_mode = 'both'  # 建议先只跑 vit_polar
    decoders = ['SC', 'SCL', 'BP', 'SCAN']  # 建议先只跑最快的这两个
    use_monte_carlo = True

    print(f"\n>>> 自动配置:")
    print(f"  距离: {test_distances}")
    print(f"  码长: N={N}, K={K}")
    print(f"  配置: MC重复={evaluator.monte_carlo_repeats}, 单次测试数={num_tests}")
    print(f"  测试模式: {test_mode}, 译码器: {decoders}")

    print("\n" + "=" * 70)
    print("开始测试...")
    print("=" * 70)

    results = evaluator.evaluate_multiple_distances(
        distances=test_distances,
        N=N, K=K, num_tests=num_tests,
        decoders=decoders,
        test_mode=test_mode,
        min_symbols=8,
        use_monte_carlo=use_monte_carlo
    )

    print("\n" + "=" * 70)
    print("✓ 全部测试完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()