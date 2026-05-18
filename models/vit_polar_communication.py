"""
重新设计的ViT+Polar通信系统

设计思路：
1. 使用较小的Polar码：N=16, K=8（码率0.5）
2. 每个符号4比特，需要4个符号传输16比特码字
3. 发送端：8比特信息 -> Polar编码 -> 16比特码字 -> 4个符号 -> 4张OAM图像
4. 接收端：4张OAM图像 -> ViT解调 -> 16比特LLR -> Polar解码 -> 8比特信息

核心改进：
- 使用与数据集规模匹配的Polar码参数
- 真正实现端到端通信（而不是重复单个符号）
- 支持多张图像的序列传输
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .polar_encoder import PolarEncoder
from .polar_decoder import PolarDecoderComplete
from .vit_oam import OAM_ViT


class ViT_Polar_Communication_System(nn.Module):
    """
    重新设计的ViT+Polar通信系统
    
    通信流程：
    1. 发送端：message_bits (8-bit) -> Polar编码 -> codeword (16-bit)
    2. 映射：16-bit -> 4个symbols (每个4-bit)
    3. 调制：每个symbol通过OAM mode编码为图像
    4. 传输：4张OAM图像
    5. 接收端：4张图像 -> ViT解调 -> 16个LLR
    6. 译码：Polar解码 -> message_bits (8-bit)
    """
    
    def __init__(
        self,
        num_classes=16,  # OAM模式数量
        polar_N=32,      # Polar码长度（增强纠错）
        polar_K=16,      # 信息位数量（增强纠错）
        image_size=224,
        decoding_method='scl',
        list_size=16,    # SCL列表增大
        use_gray_code=False,  # 使用自然二进制
        config=None
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.polar_N = polar_N
        self.polar_K = polar_K
        self.decoding_method = decoding_method
        self.list_size = list_size
        self.bits_per_symbol = 4  # 每个OAM符号承载4比特
        self.num_symbols_per_block = polar_N // self.bits_per_symbol  # 4个符号
        
        print(f"\n初始化重新设计的ViT+Polar通信系统:")
        print(f"  - Polar码: N={polar_N}, K={polar_K}, 码率={polar_K/polar_N:.3f}")
        print(f"  - 每块需要 {self.num_symbols_per_block} 个符号（{self.num_symbols_per_block}张OAM图像）")
        print(f"  - 每次传输 {polar_K} 比特信息")
        print(f"  - 译码方法: {decoding_method.upper()}")
        
        # ViT模型
        self.vit = OAM_ViT(
            num_classes=num_classes,
            image_size=image_size,
            patch_size=16,
            in_channels=1,
            embed_dim=768,
            depth=12,
            num_heads=12
        )
        
        # Polar编解码器
        self.polar_encoder = PolarEncoder(N=polar_N, K=polar_K)
        self.polar_decoder = PolarDecoderComplete(encoder=self.polar_encoder)
        
        # Gray码映射（用于符号到比特的可靠映射）
        if use_gray_code:
            self.gray_code = self._generate_gray_code()
        else:
            # 自然二进制码
            self.gray_code = {i: tuple([int(b) for b in format(i, '04b')]) 
                             for i in range(16)}
        
        print(f"  - 使用{'Gray码' if use_gray_code else '自然二进制码'}映射")
        print(f"✓ 系统初始化完成\n")
    
    def _generate_gray_code(self):
        """生成4比特Gray码"""
        gray_code = {}
        for i in range(16):
            gray = i ^ (i >> 1)
            gray_code[i] = tuple([int(b) for b in format(gray, '04b')])
        return gray_code
    
    def encode_message(self, message_bits):
        """
        编码消息
        
        Args:
            message_bits: np.array, shape=(K,), 信息比特
        
        Returns:
            codeword: np.array, shape=(N,), 编码后的码字
        """
        if len(message_bits) != self.polar_K:
            raise ValueError(f"消息长度必须是 {self.polar_K} 比特")
        
        codeword = self.polar_encoder.encode(message_bits)
        return codeword
    
    def codeword_to_symbols(self, codeword):
        """
        将码字转换为符号序列
        
        Args:
            codeword: np.array, shape=(N,), 码字比特
        
        Returns:
            symbols: np.array, shape=(num_symbols,), 符号序列（0-15）
        """
        num_symbols = self.polar_N // self.bits_per_symbol
        symbols = []
        
        for i in range(num_symbols):
            # 提取4比特
            bits = codeword[i*4:(i+1)*4]
            # 转换为符号（0-15）
            symbol = int(''.join(map(str, bits)), 2)
            symbols.append(symbol)
        
        return np.array(symbols)
    
    def symbols_to_codeword(self, symbols):
        """
        将符号序列转换为码字
        
        Args:
            symbols: np.array, shape=(num_symbols,), 符号序列
        
        Returns:
            codeword: np.array, shape=(N,), 码字比特
        """
        codeword = []
        for symbol in symbols:
            bits = [int(b) for b in format(int(symbol), '04b')]
            codeword.extend(bits)
        return np.array(codeword[:self.polar_N])
    
    def demodulate_images(self, images):
        """
        解调图像序列，得到符号概率和LLR
        
        Args:
            images: torch.Tensor, shape=(num_symbols, 1, H, W)
        
        Returns:
            symbol_probs: torch.Tensor, shape=(num_symbols, 16), 每个符号的概率分布
            bit_llrs: np.array, shape=(N,), 比特LLR
        """
        self.vit.eval()
        
        with torch.no_grad():
            # ViT分类得到每个符号的概率分布
            logits, _ = self.vit(images)  # shape: (num_symbols, 16)
            symbol_probs = F.softmax(logits, dim=1)  # shape: (num_symbols, 16)
        
        # 将符号概率转换为比特LLR
        bit_llrs = self._symbol_probs_to_bit_llrs(symbol_probs)
        
        return symbol_probs, bit_llrs
    
    def _symbol_probs_to_bit_llrs(self, symbol_probs):
        """
        将符号概率分布转换为比特LLR
        
        对于Gray码映射：
        对于第i个比特位置，LLR = log(P(bit=0) / P(bit=1))
        P(bit=0) = sum of P(symbol) for all symbols with bit_i=0
        P(bit=1) = sum of P(symbol) for all symbols with bit_i=1
        
        Args:
            symbol_probs: torch.Tensor, shape=(num_symbols, 16)
        
        Returns:
            bit_llrs: np.array, shape=(N,)
        """
        num_symbols = symbol_probs.shape[0]
        bit_llrs = []
        
        for sym_idx in range(num_symbols):
            probs = symbol_probs[sym_idx]  # shape: (16,)
            
            # 对于这个符号的4个比特
            for bit_idx in range(4):
                # 找出该比特位为0和为1的所有符号
                symbols_bit_0 = [s for s in range(16) if self.gray_code[s][bit_idx] == 0]
                symbols_bit_1 = [s for s in range(16) if self.gray_code[s][bit_idx] == 1]
                
                # 计算概率
                prob_0 = probs[symbols_bit_0].sum().item()
                prob_1 = probs[symbols_bit_1].sum().item()
                
                # 计算LLR，避免log(0)
                prob_0 = max(prob_0, 1e-10)
                prob_1 = max(prob_1, 1e-10)
                llr = np.log(prob_0 / prob_1)
                
                # 限制LLR范围
                llr = np.clip(llr, -15, 15)
                bit_llrs.append(llr)
        
        return np.array(bit_llrs)
    
    def decode_llrs(self, bit_llrs):
        """
        Polar解码
        
        Args:
            bit_llrs: np.array, shape=(N,), 比特LLR
        
        Returns:
            decoded_bits: np.array, shape=(K,), 解码后的信息比特
        """
        if self.decoding_method == 'scl':
            decoded_bits = self.polar_decoder.decode(
                bit_llrs, 
                method='scl', 
                list_size=self.list_size
            )
        elif self.decoding_method == 'bp':
            decoded_bits = self.polar_decoder.decode(
                bit_llrs, 
                method='bp', 
                max_iter=20
            )
        elif self.decoding_method == 'scan':
            decoded_bits = self.polar_decoder.decode(
                bit_llrs, 
                method='scan', 
                scan_iter=4
            )
        else:  # 'sc'
            decoded_bits = self.polar_decoder.decode(bit_llrs, method='sc')
        
        return decoded_bits
    
    def transmit_and_receive(self, message_bits, images):
        """
        完整的传输-接收流程
        
        Args:
            message_bits: np.array, shape=(K,), 要传输的信息比特
            images: torch.Tensor, shape=(num_symbols, 1, H, W), 
                    接收到的OAM图像（应该对应编码后的符号）
        
        Returns:
            decoded_bits: np.array, shape=(K,), 解码后的信息比特
            info: dict, 传输信息
        """
        # 1. 编码
        codeword = self.encode_message(message_bits)
        true_symbols = self.codeword_to_symbols(codeword)
        
        # 2. 解调
        symbol_probs, bit_llrs = self.demodulate_images(images)
        
        # 3. 硬判决得到接收符号（用于分析）
        received_symbols = torch.argmax(symbol_probs, dim=1).cpu().numpy()
        
        # 4. 解码
        decoded_bits = self.decode_llrs(bit_llrs)
        
        # 5. 统计
        info = {
            'true_symbols': true_symbols,
            'received_symbols': received_symbols,
            'symbol_errors': np.sum(true_symbols != received_symbols),
            'bit_errors': np.sum(message_bits != decoded_bits),
            'ber': np.mean(message_bits != decoded_bits),
            'ser': np.mean(true_symbols != received_symbols)
        }
        
        return decoded_bits, info
    
    def forward(self, images, mode='classify'):
        """
        前向传播
        
        Args:
            images: 输入图像
            mode: 'classify' - ViT分类
                  'demodulate' - 解调得到LLR
        
        Returns:
            根据mode返回不同结果
        """
        if mode == 'classify':
            return self.vit(images)
        elif mode == 'demodulate':
            symbol_probs, bit_llrs = self.demodulate_images(images)
            return bit_llrs
        else:
            raise ValueError(f"不支持的模式: {mode}")


def demo_communication():
    """演示完整的通信流程"""
    import torch
    from torchvision import transforms
    from PIL import Image
    import os
    
    print("="*70)
    print("ViT+Polar通信系统演示")
    print("="*70)
    
    # 初始化系统
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = ViT_Polar_Communication_System(
        num_classes=16,
        polar_N=16,
        polar_K=8,
        decoding_method='scl',
        list_size=4
    ).to(device)
    
    # 加载预训练的ViT权重
    model_path = 'saved_models/best_vit_model.pth'
    if os.path.exists(model_path):
        print(f"加载预训练模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        # 只加载ViT部分
        vit_state_dict = {k[4:]: v for k, v in checkpoint['model_state_dict'].items() 
                         if k.startswith('vit.')}
        system.vit.load_state_dict(vit_state_dict, strict=False)
        print("✓ ViT权重加载完成\n")
    
    system.eval()
    
    # 准备测试数据
    print("准备测试数据...")
    data_dir = 'train'
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # 测试消息：8比特
    message_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    print(f"原始消息 (8 bits): {message_bits}")
    print(f"消息内容: {int(''.join(map(str, message_bits)), 2)} (十进制)")
    
    # 编码
    print(f"\n编码...")
    codeword = system.encode_message(message_bits)
    print(f"Polar编码后 (16 bits): {codeword}")
    
    # 转换为符号
    symbols = system.codeword_to_symbols(codeword)
    print(f"符号序列 (4 symbols): {symbols}")
    print(f"对应OAM模式: {[format(s, '04b') for s in symbols]}")
    
    # 加载对应的OAM图像
    print(f"\n加载对应的OAM图像...")
    images = []
    for symbol in symbols:
        class_name = format(symbol, '04b')
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"警告: 类别 {class_name} 不存在")
            continue
        img_files = [f for f in os.listdir(class_dir) 
                    if f.endswith(('.jpg', '.png', '.bmp'))]
        if len(img_files) == 0:
            print(f"警告: 类别 {class_name} 没有图像")
            continue
        img_path = os.path.join(class_dir, img_files[0])
        img = Image.open(img_path).convert('L')
        img_tensor = transform(img)
        images.append(img_tensor)
        print(f"  加载: {class_name}/{img_files[0]}")
    
    if len(images) != 4:
        print(f"错误: 需要4张图像，但只找到{len(images)}张")
        return
    
    images_tensor = torch.stack(images).to(device)
    print(f"✓ 图像加载完成: {images_tensor.shape}")
    
    # 传输和接收
    print(f"\n传输和接收...")
    decoded_bits, info = system.transmit_and_receive(message_bits, images_tensor)
    
    # 结果
    print(f"\n" + "="*70)
    print("传输结果")
    print("="*70)
    print(f"发送符号: {info['true_symbols']}")
    print(f"接收符号: {info['received_symbols']}")
    print(f"符号错误: {info['symbol_errors']}/4")
    print(f"\n原始消息: {message_bits}")
    print(f"解码消息: {decoded_bits}")
    print(f"比特错误: {info['bit_errors']}/{len(message_bits)}")
    print(f"BER: {info['ber']*100:.2f}%")
    print(f"SER: {info['ser']*100:.2f}%")
    
    if info['bit_errors'] == 0:
        print(f"\n✓ 传输成功！消息完全正确恢复")
    else:
        print(f"\n⚠ 传输有误，但Polar码可能纠正了部分错误")


if __name__ == '__main__':
    demo_communication()
