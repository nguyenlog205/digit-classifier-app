# --- Giai Đoạn 1: "Builder" ---
# Giai đoạn này dùng để cài đặt các thư viện.
# Bắt đầu từ một image Python gọn nhẹ.
FROM python:3.10-slim as builder

# Đặt thư mục làm việc bên trong container
WORKDIR /app

# Sao chép file requirements.txt vào trước
# Docker sẽ cache bước này, giúp build nhanh hơn nếu file này không thay đổi
COPY requirements.txt .

# Cài đặt tất cả các thư viện cần thiết
RUN pip wheel --no-cache-dir --wheel-dir /app/wheels -r requirements.txt


# --- Giai Đoạn 2: "Final" ---
# Giai đoạn này xây dựng image cuối cùng để chạy ứng dụng, rất gọn nhẹ.
FROM python:3.10-slim

# Đặt thư mục làm việc
WORKDIR /app

# Sao chép các thư viện đã được cài đặt từ giai đoạn "builder"
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache /wheels/*

# Sao chép TOÀN BỘ code của project vào container
# Điều này bao gồm các thư mục app/, src/, outputs/, frontend/
COPY . .

# Thông báo cho Docker biết container sẽ lắng nghe ở cổng 8000
EXPOSE 8000

# Lệnh sẽ được chạy khi container khởi động
# Dùng --host 0.0.0.0 để API có thể được truy cập từ bên ngoài container
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]