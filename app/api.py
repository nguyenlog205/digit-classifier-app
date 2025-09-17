# app/api.py

import io
import os
import sys
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

# Thêm đường dẫn thư mục gốc vào hệ thống để có thể import từ 'src'
# Điều này đảm bảo code chạy được khi gọi từ Docker hoặc uvicorn
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import hàm dự đoán từ file predictor.py
# Dấu '.' ở đầu (.predictor) có nghĩa là import từ cùng một thư mục (app/)
from .predictor import predict_digit

# --------------------------------------------------------------------------
# 1. KHỞI TẠO ỨNG DỤNG FASTAPI
# --------------------------------------------------------------------------
app = FastAPI(
    title="API Nhận Dạng Chữ Số Viết Tay",
    description="Một API sử dụng model PyTorch đã được huấn luyện để dự đoán chữ số từ ảnh.",
    version="1.0.0"
)

# --------------------------------------------------------------------------
# 2. CẤU HÌNH MIDDLEWARE (CORS)
# --------------------------------------------------------------------------
# CORS (Cross-Origin Resource Sharing) cho phép frontend (chạy ở domain khác)
# có thể gửi yêu cầu đến API này. Cần thiết cho việc phát triển local.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả các nguồn gốc
    allow_credentials=True,
    allow_methods=["*"],  # Cho phép tất cả các phương thức (GET, POST, etc.)
    allow_headers=["*"],  # Cho phép tất cả các headers
)

# --------------------------------------------------------------------------
# 3. ĐỊNH NGHĨA CÁC ENDPOINTS
# --------------------------------------------------------------------------

@app.post("/predict/", summary="Dự đoán chữ số từ ảnh")
async def predict(file: UploadFile = File(...)):
    """
    Endpoint chính để nhận một file ảnh, dự đoán chữ số và trả về kết quả.

    - **file**: Một file ảnh (PNG, JPG, etc.) được gửi lên dưới dạng form data.
    - **Returns**: Một đối tượng JSON chứa chữ số dự đoán và độ tự tin.
    """
    try:
        # Đọc nội dung file ảnh mà client gửi lên
        contents = await file.read()
        
        # Chuyển nội dung bytes thành một đối tượng ảnh của thư viện Pillow
        image = Image.open(io.BytesIO(contents))
        
        # Gọi hàm dự đoán chuyên dụng từ predictor.py
        prediction, confidence = predict_digit(image)
        
        # Trả về kết quả thành công dưới dạng JSON
        return {
            "predicted_digit": prediction,
            "confidence": f"{confidence:.2f}%"
        }
    except Exception as e:
        # Nếu có lỗi xảy ra trong quá trình xử lý, trả về một thông báo lỗi
        return {"error": f"An error occurred: {str(e)}"}

# --------------------------------------------------------------------------
# 4. MOUNT THƯ MỤC STATIC (FRONTEND)
# --------------------------------------------------------------------------
# Dòng này phải được đặt ở cuối cùng, sau khi đã định nghĩa các endpoint API.
# Nó sẽ biến server FastAPI thành một web server có thể phục vụ các file tĩnh.
# Yêu cầu đến "/" sẽ tự động được phục vụ file `index.html` trong thư mục `frontend`.
app.mount("/", StaticFiles(directory="frontend", html=True), name="static")