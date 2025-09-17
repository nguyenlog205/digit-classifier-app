# app/predictor.py

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import os

# Import class model từ thư mục src
# Cần thêm đường dẫn của src vào hệ thống để Python có thể tìm thấy
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.model import DigitClassifier

# --- KHỞI TẠO CÁC THÀNH PHẦN CỐ ĐỊNH ---

# Đường dẫn đến model tốt nhất đã được lưu
MODEL_PATH = "outputs/checkpoints/best_model.pth"

# 1. Khởi tạo kiến trúc model
model = DigitClassifier()

# 2. Tải các trọng số đã được huấn luyện
# dùng map_location='cpu' để đảm bảo model chạy được trên cả máy không có GPU
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))

# 3. Chuyển model sang chế độ dự đoán (rất quan trọng!)
model.eval()

# 4. Định nghĩa chuỗi các phép biến đổi ảnh
# Phải giống hệt như lúc huấn luyện
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# --- HÀM DỰ ĐOÁN CHÍNH ---

def predict_digit(image: Image.Image):
    """
    Hàm nhận một đối tượng ảnh PIL, tiền xử lý và trả về dự đoán.
    
    Args:
        image (PIL.Image.Image): Ảnh đầu vào từ canvas hoặc file upload.

    Returns:
        tuple: (predicted_class, confidence)
    """
    # 1. Đảm bảo ảnh là ảnh xám
    image = image.convert('L')
    
    # 2. Đảo ngược màu sắc (Invert colors)
    # Canvas: nét đen trên nền trắng. MNIST: nét trắng trên nền đen.
    image = ImageOps.invert(image)

    # 3. Áp dụng các phép biến đổi
    image_tensor = transform(image)
    
    # 4. Thêm chiều batch (batch size = 1)
    image_tensor = image_tensor.unsqueeze(0) 

    # 5. Thực hiện dự đoán
    with torch.no_grad(): # Tắt việc tính gradient để tăng tốc
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

    # Trả về kết quả
    return predicted_class.item(), confidence.item() * 100