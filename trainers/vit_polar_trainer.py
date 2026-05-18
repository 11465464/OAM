import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import json
import matplotlib.pyplot as plt
import torch.nn.functional as F

class ViTPolarTrainer:
    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config

        # 损失函数
        self.classification_criterion = nn.CrossEntropyLoss()
        # 修复置信度损失函数 - 使用合适的损失函数
        self.confidence_criterion = nn.BCEWithLogitsLoss()

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.TRAINING_CONFIG['learning_rate'],
            weight_decay=config.TRAINING_CONFIG['weight_decay']
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.TRAINING_CONFIG['num_epochs']
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }

    # 在 vit_polar_trainer.py 中改进训练策略
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')

        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            batch_size = images.size(0)

            self.optimizer.zero_grad()

            # 前向传播
            class_logits, confidence_scores = self.model(images, mode='classification')

            # 分类损失
            cls_loss = self.classification_criterion(class_logits, labels)

            # 改进的置信度损失
            with torch.no_grad():
                pred_probs = torch.softmax(class_logits, dim=1)
                max_probs, predicted = torch.max(pred_probs, 1)

                # 使用预测概率作为目标置信度（更平滑）
                target_confidences = torch.zeros_like(confidence_scores)
                for i in range(batch_size):
                    target_confidences[i, predicted[i]] = max_probs[i]

            # 置信度损失 - 使用MSE损失
            conf_loss = F.mse_loss(confidence_scores, target_confidences)

            # 动态权重调整
            conf_weight = 0.1 * min(1.0, epoch / 20)  # 逐渐增加置信度损失权重

            # 总损失
            loss = cls_loss + conf_weight * conf_loss

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Cls_Loss': f'{cls_loss.item():.4f}',
                'Conf_Loss': f'{conf_loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def validate(self):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                class_logits, confidence_scores = self.model(images, mode='classification')
                loss = self.classification_criterion(class_logits, labels)

                total_loss += loss.item()
                _, predicted = torch.max(class_logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def train(self, num_epochs):
        best_accuracy = 0

        print("开始训练ViT+Polar模型...")
        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"测试集大小: {len(self.val_loader.dataset)}")
        print(f"批大小: {self.config.TRAINING_CONFIG['batch_size']}")
        print(f"总轮数: {num_epochs}")
        print("-" * 60)

        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()

            # 更新学习率
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            print(f'Epoch {epoch + 1}/{num_epochs}:')
            print(f'  训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
            print(f'  验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%')
            print(f'  学习率: {current_lr:.6f}')

            # 保存最佳模型
            if val_acc > best_accuracy:
                best_accuracy = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_accuracy': val_acc,
                    'train_accuracy': train_acc,
                    'loss': val_loss
                }, 'best_vit_polar_model.pth')
                print(f'  ✅ 新的最佳模型已保存，验证准确率: {val_acc:.2f}%')

            print("-" * 50)

        print(f"训练完成! 最佳验证准确率: {best_accuracy:.2f}%")
        return self.history

    def plot_training_history(self, history, filename='training_curves.png'):
        """绘制训练曲线（使用中文字体）"""
        # 使用已安装的文泉驿微米黑字体
        plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
        plt.rcParams["axes.unicode_minus"] = False

        # 创建画布
        plt.figure(figsize=(18, 6))
        plt.suptitle('ViT+Polar 模型训练曲线（总轮次：{} Epochs）'.format(len(history['train_loss'])),
                     fontsize=14, fontweight='bold', y=1.02)

        # 损失曲线
        plt.subplot(1, 3, 1)
        plt.plot(history['train_loss'], label='训练损失', color='blue', linewidth=2)
        plt.plot(history['val_loss'], label='验证损失', color='red', linewidth=2)
        plt.title('训练与验证损失变化', fontsize=12, fontweight='bold')
        plt.xlabel('训练轮次（Epoch）', fontsize=10)
        plt.ylabel('损失值（Loss）', fontsize=10)
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)

        # 准确率曲线
        plt.subplot(1, 3, 2)
        plt.plot(history['train_acc'], label='训练准确率', color='blue', linewidth=2)
        plt.plot(history['val_acc'], label='验证准确率', color='red', linewidth=2)
        plt.title('训练与验证准确率变化', fontsize=12, fontweight='bold')
        plt.xlabel('训练轮次（Epoch）', fontsize=10)
        plt.ylabel('准确率（%）', fontsize=10)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)

        # 学习率曲线
        plt.subplot(1, 3, 3)
        plt.plot(history['learning_rates'], label='学习率', color='green', linewidth=2)
        plt.title('学习率变化', fontsize=12, fontweight='bold')
        plt.xlabel('训练轮次（Epoch）', fontsize=10)
        plt.ylabel('学习率', fontsize=10)
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)

        # 保存图像
        plt.tight_layout()
        os.makedirs('logs', exist_ok=True)
        plt.savefig(
            os.path.join('logs', filename),
            dpi=300,
            bbox_inches='tight',
            facecolor='white'
        )
        plt.close()