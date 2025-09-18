# Digit Classifier API Service

A comprehensive FastAPI-based API for recognizing handwritten digits.  
Supports running locally for development or via Docker for containerized deployment.

The project structure follows these
```bash
project/
├─ app/
│  └─ api.py         # FastAPI app definition
├─ data/             # Sample data
├─ models/           # Trained models saved here
├─ train.py          # Script to train the digit classifier
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

## 1. Requirements

- Python 3.11+
- `pip`
- Docker (optional, for containerized deployment)



## 2. Installation

**1. Clone the repository:**

```bash
git clone https://github.com/nguyenlog205/digit-classifier-app.git
cd digit-classifier-app
```
**2. Create a virtual environment and install dependencies:**

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 3. Training model
Run
```bash
python train.py
```

After training, the best model will be saved to `./outputs/`


## 4. Running the API locally

**1. Start the API locally**
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

**2. Access the API in your browser or Postman**

```bash
http://localhost:8000
```
- Swagger UI: http://localhost:8000/docs 
- ReDoc: http://localhost:8000/redoc

## 5. Running with Docker
**1. Build the Docker image**
```bash
docker build -t digit-classifier-api .
```
**2. Build the container**
```bash
docker run -p 8000:8000 digit-classifier-api
```
**3. Access the API**

```bash
http://localhost:8000
```
