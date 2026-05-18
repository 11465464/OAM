# -*- coding: utf-8 -*-
"""
BER方差 vs 传输距离（完全参考ABER测试代码逻辑，批处理极速版，防OOM）

核心优化（完全继承自你的ABER代码）：
1. 【核心】小批量ViT批处理推理（Mini-Batch），一次跑8张图，用完就清显存
2. 【核心】逻辑：收集路径 -> 批量推理 -> 查表译码，速度极快
3. 【核心】每测完一个距离立即保存，不怕程序中断
4. 配置简单：直接在main()最上面改参数
5. 统计严谨：输出 mean(均值)、variance(方差)、std(标准差)、min、max

默认配置（与你的ABER测试对齐）：
- Polar: N=32, K=16
- 每个距离测试消息数: 2000 (足够计算稳定方差)
- 批处理大小: 8 (显存6G建议8，12G建议16)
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


class BERVarianceEvaluation:
    """基于传输距离的BER方差评估系统（完全继承ABER代码逻辑）"""

    def __init__(self, vit_model_path='saved_models/best_vit_model.pth',
                 data_dir='train'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_dir = data_dir

        print("=" * 70)
        print("初始化BER方差评估系统 (批处理极速+防OOM版)")
        print("=" * 70)

        # 加载ViT模型（完全复制你的ABER代码）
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

        # 图像预处理（完全复制你的ABER代码）
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        # 加载测试图像并按距离分组（完全复制你的ABER代码）
        self.test_images_by_distance = self._load_images_by_distance()
        print(f"✓ 测试图像加载完成，共找到 {len(self.test_images_by_distance)} 个传输距离")

        # 打印距离分布统计（完全复制你的ABER代码）
        self._print_distance_stats()

    def extract_distance_from_filename(self, filename):
        """从文件名中提取传输距离（完全复制你的ABER代码）"""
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
        """从文件名中提取符号（模态）（完全复制你的ABER代码）"""
        pattern = r'_(\d+)m_'
        match = re.search(pattern, str(filename))
        if match:
            return int(match.group(1))
        return 0

    def _load_images_by_distance(self):
        """按传输距离加载所有测试图像（完全复制你的ABER代码）"""
        images_by_distance = defaultdict(lambda: defaultdict(list))
        total_images = 0
        for symbol in range(16):
            symbol_dir = Path(f'{self.data_dir}/{symbol:04b}')
            if not symbol_dir.exists():
                continue
            for img_path in symbol_dir.glob('*.jpg'):
                distance = self.extract_distance_from_filename(img_path.name)
                images_by_distance[distance][symbol].append(img_path)
                total_images += 1
        print(f"总图像数: {total_images}")
        return dict(images_by_distance)

    def _print_distance_stats(self):
        """打印距离分布统计信息（完全复制你的ABER代码）"""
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

    # ================== 【核心继承】小批量推理函数（完全复制你的ABER代码） ==================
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
            batch_paths = img_paths[i: i + mini_batch_size]
            batch_tensors = []
            for p in batch_paths:
                try:
                    img = Image.open(p)
                    img_tensor = self.transform(img).unsqueeze(0)
                    batch_tensors.append(img_tensor)
                except Exception as e:
                    batch_tensors.append(torch.zeros(1, 1, 224, 224))

            if not batch_tensors:
                continue

            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)

            with torch.no_grad():
                class_logits, _ = self.vit(batch_tensor)
                probs = F.softmax(class_logits, dim=1).cpu().numpy()

            all_probs.append(probs)

            # 清理显存碎片
            del batch_tensor, class_logits
            torch.cuda.empty_cache()

        if all_probs:
            return np.vstack(all_probs)
        else:
            return np.array([])

    # =========================================================================

    def symbol_to_bits(self, symbol, num_bits=4):
        """将符号转换为比特数组（完全复制你的ABER代码）"""
        return np.array([(symbol >> (num_bits - 1 - i)) & 1 for i in range(num_bits)])

    def bits_to_symbol(self, bits):
        """将比特数组转换为符号（完全复制你的ABER代码）"""
        symbol = 0
        for bit in bits:
            symbol = (symbol << 1) | int(bit)
        return symbol

    def calculate_llr(self, probs):
        """计算比特的对数似然比(LLR)（完全复制你的ABER代码）"""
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

    # ================== 【核心优化】方差测试主逻辑（参考ABER代码结构） ==================
    def test_variance_at_distance(self, distance, N=32, K=16, runs=2000,
                                  decoders=None, mini_batch_size=8, skip_if_incomplete=True):
        """
        测试单个距离的BER方差
        优化逻辑：分小Batch跑，每Batch收集路径 -> 批量推理 -> 查表译码
        """
        if distance not in self.test_images_by_distance:
            print(f"⚠ 距离 {distance}m 没有数据，跳过测试")
            return None

        distance_images = self.test_images_by_distance[distance]
        symbols_available = len(distance_images)

        if skip_if_incomplete and symbols_available < 16:
            print(f"⚠ 距离 {distance}m 只有 {symbols_available} 个符号（需要16个），跳过测试")
            return None

        if decoders is None:
            decoders = ['ViT-only', 'SC', 'SCL']

        # 初始化编解码器
        encoder = PolarEncoder(N=N, K=K)
        decoder_obj = PolarDecoderComplete(encoder=encoder)

        results = {}
        # 每200轮作为一个小Batch，防止内存溢出
        inner_batch_size = 200

        for decoder_type in decoders:
            print(f"\n  测试算法: {decoder_type} @ {distance}m")
            all_bers = []

            # 分小Batch跑
            num_inner_batches = (runs + inner_batch_size - 1) // inner_batch_size

            for inner_batch_idx in tqdm(range(num_inner_batches), desc=f"    {decoder_type} 进度", leave=False):
                current_batch_size = min(inner_batch_size, runs - inner_batch_idx * inner_batch_size)
                if current_batch_size <= 0:
                    break

                # 1. 先收集这个小Batch的所有图片路径
                mc_test_data = []
                all_img_paths_collected = []

                for test_idx in range(current_batch_size):
                    if decoder_type == 'ViT-only':
                        # ViT-only: 随机选一个符号
                        symbol = np.random.randint(0, 16)
                        if symbol in distance_images and len(distance_images[symbol]) > 0:
                            img_path = np.random.choice(distance_images[symbol])
                            mc_test_data.append(('ViT-only', symbol, img_path))
                            all_img_paths_collected.append(img_path)
                        else:
                            mc_test_data.append(('ViT-only', symbol, None))
                    else:
                        # ViT-Polar: 随机一条消息
                        info_bits = np.random.randint(0, 2, K)
                        coded_bits = encoder.encode(info_bits)

                        symbols = []
                        img_paths_this_test = []
                        for i in range(0, N, 4):
                            symbol = self.bits_to_symbol(coded_bits[i:i + 4])
                            symbols.append(symbol)
                            if symbol in distance_images and len(distance_images[symbol]) > 0:
                                img_path = np.random.choice(distance_images[symbol])
                                img_paths_this_test.append(img_path)
                                all_img_paths_collected.append(img_path)
                            else:
                                img_paths_this_test.append(None)

                        mc_test_data.append(('Polar', info_bits, coded_bits, symbols, img_paths_this_test))

                # 2. 批量推理这个小Batch的所有图片
                path_to_prob_idx = {}
                if all_img_paths_collected:
                    batch_probs = self.classify_images_batch(all_img_paths_collected, mini_batch_size=mini_batch_size)
                    for idx, p in enumerate(all_img_paths_collected):
                        path_to_prob_idx[p] = idx

                # 3. 查表译码，计算BER
                for data in mc_test_data:
                    if data[0] == 'ViT-only':
                        _, symbol, img_path = data
                        if img_path is not None and img_path in path_to_prob_idx:
                            probs = batch_probs[path_to_prob_idx[img_path]]
                            pred_symbol = np.argmax(probs)
                            if pred_symbol == symbol:
                                all_bers.append(0.0)
                            else:
                                gt_bits = self.symbol_to_bits(symbol)
                                pd_bits = self.symbol_to_bits(pred_symbol)
                                all_bers.append(float(np.sum(gt_bits != pd_bits) / 4.0))
                        else:
                            all_bers.append(1.0)
                    else:
                        _, info_bits, coded_bits, symbols, img_paths_this_test = data
                        llr_sequence = []
                        for i, img_path in enumerate(img_paths_this_test):
                            if img_path is not None and img_path in path_to_prob_idx:
                                probs = batch_probs[path_to_prob_idx[img_path]]
                                llr_sequence.extend(self.calculate_llr(probs))
                            else:
                                llr_sequence.extend(np.random.randn(4) * 0.1)

                        llr_sequence = np.array(llr_sequence)
                        try:
                            if decoder_type == 'SC':
                                decoded = decoder_obj.decode(llr_sequence, method='sc')
                            elif decoder_type == 'SCL':
                                decoded = decoder_obj.decode(llr_sequence, method='scl', list_size=8)
                            elif decoder_type == 'BP':
                                decoded = decoder_obj.decode(llr_sequence, method='bp', max_iter=50)
                            elif decoder_type == 'SCAN':
                                decoded = decoder_obj.decode(llr_sequence, method='scan', scan_iter=4)
                            else:
                                decoded = info_bits

                            ber = float(np.sum(info_bits != decoded) / K)
                            all_bers.append(ber)
                        except Exception as e:
                            all_bers.append(1.0)

                # 清理内存
                del mc_test_data, all_img_paths_collected
                if 'batch_probs' in locals():
                    del batch_probs
                torch.cuda.empty_cache()

            # 计算统计量
            arr = np.array(all_bers, dtype=np.float64)
            results[decoder_type] = {
                'runs': int(len(arr)),
                'mean': float(np.mean(arr)),
                'variance': float(np.var(arr)),
                'std': float(np.std(arr)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                # 可选：保存所有BER值，方便后续画直方图
                # 'all_bers': [float(x) for x in arr]
            }

            print(
                f"    完成: Mean={results[decoder_type]['mean']:.3e}, Var={results[decoder_type]['variance']:.3e}, Std={results[decoder_type]['std']:.3e}")

        return results

    def evaluate_multiple_distances(self, distances=None, N=32, K=16, runs=2000,
                                    decoders=None, mini_batch_size=8, min_symbols=16, save_dir='variance_results'):
        """评估多个传输距离下的BER方差"""
        if distances is None:
            complete_distances = []
            for distance in sorted(self.test_images_by_distance.keys()):
                if len(self.test_images_by_distance[distance]) >= min_symbols:
                    complete_distances.append(distance)
            if not complete_distances:
                complete_distances = sorted(self.test_images_by_distance.keys())[:5]
            distances = complete_distances

        if decoders is None:
            decoders = ['ViT-only', 'SC', 'SCL']

        print(f"\n计划测试的距离: {distances}")
        print(f"测试算法: {decoders}")
        print(f"每个距离测试消息数: {runs}")
        print(f"批处理大小: {mini_batch_size}")

        all_results = {}
        output_dir = Path(save_dir)
        output_dir.mkdir(exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')

        print("\n" + "=" * 80)
        print("开始多距离BER方差评估")
        print("=" * 80)

        for distance in distances:
            print(f"\n{'=' * 70}")
            print(f"处理距离: {distance}m")
            print(f"{'=' * 70}")

            distance_results = self.test_variance_at_distance(
                distance, N, K, runs, decoders, mini_batch_size,
                skip_if_incomplete=(min_symbols >= 16)
            )

            if distance_results:
                all_results[distance] = distance_results
                print(f"\n💾 距离 {distance}m 测试完成，正在保存当前进度...")
                self._save_results(all_results, output_dir, N, K, runs, decoders, timestamp)

        if not all_results:
            print("⚠ 没有成功测试任何距离")
            return None

        print("\n" + "=" * 80)
        print("✓ 全部测试完成！")
        print("=" * 80)
        return all_results

    def _save_results(self, all_results, output_dir, N, K, runs, decoders, timestamp):
        """保存结果（每测完一个距离保存一次）"""
        output_data = {
            'timestamp': timestamp,
            'test_configuration': {
                'N': N, 'K': K, 'code_rate': K / N,
                'runs_per_distance': runs,
                'algorithms': decoders,
                'distances': sorted(all_results.keys())
            },
            'results_by_distance': {}
        }

        for distance, results in all_results.items():
            output_data['results_by_distance'][str(distance)] = {}
            for algorithm, stats in results.items():
                output_data['results_by_distance'][str(distance)][algorithm] = stats

        filename = f'ber_variance_N{N}_K{K}_runs{runs}_{timestamp}.json'
        output_file = output_dir / filename

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"✓ 结果已保存: {output_file.name}")


def main():
    """主函数（直接在这里改配置即可）"""
    print("=" * 70)
    print("OAM光通信系统BER方差测试 (批处理极速+防OOM版)")
    print("=" * 70)

    vit_model_path = 'saved_models/best_vit_model.pth'
    data_dir = 'train'

    evaluator = BERVarianceEvaluation(
        vit_model_path=vit_model_path,
        data_dir=data_dir
    )

    # ================== 【关键配置】在这里手动设置，不用每次都输入 ==================
    # 距离设置：None表示自动用完整距离，或者手动写 [1000, 1500, 2000]
    test_distances = [1000,2000,1100,1200,1300,1400,1500,1600,1700,1800,1900]

    # 码长设置（与ABER测试对齐）
    N = 32
    K = 16

    # 【重要】每个距离测试消息数：2000足够计算稳定方差
    runs = 2000

    # 算法设置：先跑快的 ['ViT-only', 'SC', 'SCL']，或者全测 ['ViT-only', 'SC', 'SCL', 'BP', 'SCAN']
    decoders = ['ViT-only', 'SC', 'SCL', 'BP', 'SCAN']

    # 显存设置：6GB显存建议8，12GB建议16，24GB建议32
    mini_batch_size = 8

    # 保存目录
    save_dir = 'variance_results'
    # ==================================================================================

    evaluator.evaluate_multiple_distances(
        distances=test_distances,
        N=N, K=K, runs=runs,
        decoders=decoders,
        mini_batch_size=mini_batch_size,
        min_symbols=16,
        save_dir=save_dir
    )


if __name__ == '__main__':
    main()