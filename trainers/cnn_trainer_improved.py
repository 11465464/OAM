# 修改文件: trainers/cnn_trainer_improved.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt


class CNN_Trainer_Improved:
    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config

        # 损失函数
        self.criterion = nn.CrossEntropyLoss()

        # 优化器 - 使用较小的学习率
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=1e-4,  # 较小的学习率
            weight_decay=1e-4  # 权重衰减
        )

        # 学习率调度器 - 修复版本兼容性问题
        try:
            # 尝试使用带verbose参数的版本
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=5, verbose=True
            )
        except TypeError:
            # 如果不支持verbose参数，使用不带verbose的版本
            print("警告: 当前PyTorch版本不支持verbose参数，使用简化版本")
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=5
            )

        # 早停机制
        self.patience = 10
        self.best_val_loss = float('inf')
        self.best_val_acc = 0
        self.best_epoch = 0
        self.counter = 0

        # 训练历史
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rates': []
        }

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'CNN Epoch {epoch + 1}')

        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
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
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def train(self, num_epochs):
        print("开始训练改进的CNN模型...")
        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"验证集大小: {len(self.val_loader.dataset)}")
        print(f"总轮数: {num_epochs}")
        print("-" * 60)

        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()

            # 记录当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']

            # 更新学习率调度器
            self.scheduler.step(val_acc)

            # 检查学习率是否变化
            new_lr = self.optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                print(f"  学习率调整: {current_lr:.6f} -> {new_lr:.6f}")
            current_lr = new_lr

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
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.counter = 0

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_accuracy': val_acc,
                    'train_accuracy': train_acc,
                    'val_loss': val_loss,
                    'config': self.config
                }, 'best_cnn_model_improved.pth')
                print(f'  ✅ 新的最佳CNN模型已保存，验证准确率: {val_acc:.2f}%')
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f'  ⏹️ 早停在第 {epoch + 1} 轮')
                    break

            print("-" * 50)

        print(f"CNN训练完成! 最佳验证准确率: {self.best_val_acc:.2f}%")
        return self.history

    def plot_training_curves(self, save_path='cnn_training_curves.png'):
        """绘制训练曲线"""
        plt.figure(figsize=(15, 5))

        # 损失曲线
        plt.subplot(1, 3, 1)
        plt.plot(self.history['train_loss'], label='训练损失', linewidth=2)
        plt.plot(self.history['val_loss'], label='验证损失', linewidth=2)
        plt.title('损失曲线', fontsize=12, fontweight='bold')
        plt.xlabel('轮次', fontsize=10)
        plt.ylabel('损失', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 准确率曲线
        plt.subplot(1, 3, 2)
        plt.plot(self.history['train_acc'], label='训练准确率', linewidth=2)
        plt.plot(self.history['val_acc'], label='验证准确率', linewidth=2)
        plt.axhline(y=self.best_val_acc, color='r', linestyle='--', alpha=0.5, label=f'最佳: {self.best_val_acc:.2f}%')
        plt.title('准确率曲线', fontsize=12, fontweight='bold')
        plt.xlabel('轮次', fontsize=10)
        plt.ylabel('准确率 (%)', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 学习率曲线
        plt.subplot(1, 3, 3)
        plt.plot(self.history['learning_rates'], label='学习率', linewidth=2, color='green')
        plt.title('学习率变化', fontsize=12, fontweight='bold')
        plt.xlabel('轮次', fontsize=10)
        plt.ylabel('学习率', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.suptitle('CNN模型训练曲线', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        os.makedirs('logs', exist_ok=True)
        plt.savefig(os.path.join('logs', save_path), dpi=300, bbox_inches='tight')
        plt.show()
        print(f"训练曲线已保存至: logs/{save_path}")