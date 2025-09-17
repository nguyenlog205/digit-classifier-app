import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from model import digitClassifier


def load_model(model_path="digit_classifier.pth", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = digitClassifier().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),   # đảm bảo ảnh grayscale
        transforms.Resize((28, 28)),                   # resize về 28x28
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    image = Image.open(image_path)
    return transform(image).unsqueeze(0)  # thêm batch dimension


def predict(image_path, model, device):
    image_tensor = preprocess_image(image_path).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()


if __name__ == "__main__":
    model, device = load_model("digit_classifier.pth")
    test_image = "my_digit.png"  # thay bằng ảnh của bạn
    result = predict(test_image, model, device)
    print(f"Predicted digit: {result}")
