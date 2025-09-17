// Lấy các thành phần từ HTML
const canvas = document.getElementById('digit-canvas');
const ctx = canvas.getContext('2d');
const predictBtn = document.getElementById('predict-btn');
const clearBtn = document.getElementById('clear-btn');
const resultLabel = document.getElementById('result-label');

let isDrawing = false;

// Thiết lập nét vẽ
ctx.lineWidth = 35;
ctx.lineCap = 'round';
ctx.strokeStyle = 'white';

// Các hàm xử lý vẽ
function startDrawing(e) {
    isDrawing = true;
    draw(e);
}
function stopDrawing() {
    isDrawing = false;
    ctx.beginPath(); // Reset a new path
}
function draw(e) {
    if (!isDrawing) return;
    // Lấy tọa độ chuột so với canvas
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
}

// Hàm xóa canvas
function clearCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    resultLabel.innerText = "Kết quả: ...";
}

// Hàm dự đoán (quan trọng nhất)
async function predict() {
    // 1. Lấy dữ liệu ảnh từ canvas
    canvas.toBlob(async function(blob) {
        // 2. Tạo form data để gửi đi
        const formData = new FormData();
        formData.append('file', blob, 'digit.png');

        // 3. Gọi API FastAPI
        try {
            resultLabel.innerText = "Đang dự đoán...";
            const response = await fetch('http://127.0.0.1:8000/predict/', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();
            
            // 4. Hiển thị kết quả
            resultLabel.innerText = `Kết quả: ${data.predicted_digit} (${data.confidence})`;
        } catch (error) {
            resultLabel.innerText = "Lỗi! Không thể kết nối tới server.";
            console.error("Error:", error);
        }
    });
}


// Gắn các hàm vào sự kiện
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mousemove', draw);
clearBtn.addEventListener('click', clearCanvas);
predictBtn.addEventListener('click', predict);