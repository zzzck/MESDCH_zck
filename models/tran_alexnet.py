import torch
import torch.nn as nn
import torch.optim as optim
from models.alexnet import alexnet
from dataset.mirflckr25k import get_single_datasets
from tqdm import tqdm
import os


def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            # mirflckr25k.py中的数据加载器返回的是图像、文本和标签
            images, _, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_loader):.4f}')

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                query_images, _, query_labels = batch
                query_images = query_images.to(device)
                query_labels = query_labels.to(device)

                outputs = model(query_images)
                loss = criterion(outputs, query_labels)
                val_loss += loss.item()

        print(f'Validation Loss: {val_loss / len(val_loader):.4f}')

    return model


def main():
    # Parameters
    batch_size = 32
    num_epochs = 10
    learning_rate = 0.001
    bitlen = 4096  # 可以根据需要调整

    # 使用mirflckr25k.py中的函数加载数据
    train_loader, val_loader = get_single_datasets(batch_size=batch_size)

    # Initialize model
    model = alexnet(bitlen=bitlen, pretrained=True)

    # Train model
    trained_model = train_model(model, train_loader, val_loader, num_epochs, learning_rate)

    # Save model
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(trained_model.state_dict(), 'checkpoints/alexnet_mirflickr25k.pth')


if __name__ == '__main__':
    main()
