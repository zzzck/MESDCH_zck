import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.alexnet import alexnet
from dataset.mirflckr25k import get_single_datasets
from tqdm import tqdm
import os


def pretrain_alexnet(bit, num_epochs=50, batch_size=128, learning_rate=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 获取数据集
    tranin_data, valid_data = get_single_datasets(batch_size=batch_size)
    # train_loader, valid_loader = get_single_datasets(batch_size=batch_size)

    # 初始化模型
    model = alexnet(bit, pretrained=False, mode='classify')  # 使用ImageNet预训练权重
    model = model.to(device)

    # 定义损失函数和优化器
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    best_loss = float('inf')

    train_loader = DataLoader(tranin_data, batch_size=batch_size, shuffle=False)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False)
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            # images, _, labels = batch
            images = batch['img']
            labels = batch['label']
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in valid_loader:
                images = batch['img']
                labels = batch['label']
                images = images.to(device)
                labels = labels.to(device)
                # images, _, labels = batch
                # images = images.to(device)
                # labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        avg_val_loss = val_loss / len(valid_loader)

        print(f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')

        # 保存最佳模型
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            os.makedirs('pretrained', exist_ok=True)
            torch.save(model.state_dict(), f'pretrained/alexnet_mirflickr_{bit}bit.pth')

        scheduler.step()

    return model


if __name__ == '__main__':
    bit = 64  # 与MESDCH中使用的bit长度一致
    model = pretrain_alexnet(bit)
