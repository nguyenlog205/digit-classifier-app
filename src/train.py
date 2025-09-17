# src/train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import ToTensor, Normalize, Compose
import os

# Import các class tùy chỉnh từ các file khác trong 'src'
from model import DigitClassifier 
from dataset import LocalMNISTDataset

def main():
    """
    Hàm chính chứa toàn bộ logic huấn luyện.
    """
    # --- 1. Thiết Lập Cấu Hình & Môi Trường ---

    LEARNING_RATE = 0.001
    BATCH_SIZE = 64
    EPOCHS = 15

    CHECKPOINT_DIR = 'outputs/checkpoints'
    LOG_DIR = 'outputs/logs'
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    TRAIN_IMAGES_PATH = 'data/train-images.idx3-ubyte'
    TRAIN_LABELS_PATH = 'data/train-labels.idx1-ubyte'
    VAL_IMAGES_PATH = 'data/t10k-images.idx3-ubyte'
    VAL_LABELS_PATH = 'data/t10k-labels.idx1-ubyte'

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    writer = SummaryWriter(os.path.join(LOG_DIR, 'digit_classifier_inception_v1'))

    # --- 2. Chuẩn Bị Dữ Liệu ---

    transform = Compose([
        ToTensor(),
        Normalize((0.1307,), (0.3081,))
    ])

    try:
        train_dataset = LocalMNISTDataset(images_path=TRAIN_IMAGES_PATH, labels_path=TRAIN_LABELS_PATH, transform=transform)
        val_dataset = LocalMNISTDataset(images_path=VAL_IMAGES_PATH, labels_path=VAL_LABELS_PATH, transform=transform)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file dữ liệu MNIST. Hãy chắc chắn bạn đã đặt các file .idx3-ubyte vào thư mục 'data/'.")
        exit()

    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # --- 3. Khởi Tạo Model, Loss, Optimizer ---

    model = DigitClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 4. Vòng Lặp Huấn Luyện ---

    best_val_loss = float('inf')

    print("="*30)
    print("Starting training...")
    print("="*30)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)
            scores = model(data)
            loss = criterion(scores, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        writer.add_scalar('Loss/train', avg_train_loss, epoch)

        model.eval()
        val_loss, num_correct, num_samples = 0.0, 0, 0
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(device), targets.to(device)
                scores = model(data)
                loss = criterion(scores, targets)
                val_loss += loss.item()
                _, predictions = scores.max(1)
                num_correct += (predictions == targets).sum()
                num_samples += predictions.size(0)

        avg_val_loss = val_loss / len(val_loader)
        accuracy = (num_correct / num_samples) * 100
        writer.add_scalar('Loss/validation', avg_val_loss, epoch)
        writer.add_scalar('Accuracy/validation', accuracy, epoch)

        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy:.2f}%")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"    -> ✅ New best model saved with val_loss: {best_val_loss:.4f}")

    # --- 5. Kết Thúc ---
    writer.close()
    print("="*30)
    print("Training finished!")
    print(f"Best model saved at: {BEST_MODEL_PATH}")
    print("="*30)

# Khối bảo vệ để code chỉ chạy khi file được thực thi trực tiếp
if __name__ == '__main__':
    main()