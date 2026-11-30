# Big Data Real-Time Fraud Detection System

For the three-dataset thesis experiments, verified results and Windows demo commands, see [Thực nghiệm trên ba bộ dữ liệu](THUC_NGHIEM_3_DATASET.md).

A thesis prototype for streaming fraud detection. Kafka ingests events, Spark scores them, Redis holds the blacklist, PostgreSQL serves Streamlit, and Delta Lake stores analytical data on a local SeaweedFS S3 endpoint. Airflow and MLflow handle scheduled training and experiment tracking.

This project builds on [Vantoan252003/BigDataFraudDetection](https://github.com/Vantoan252003/BigDataFraudDetection).

---

## Architecture

Below is the high-level architecture of the Big Data Fraud Detection System, detailing the dual-write streaming path and the automated batch/orchestration path.

![Big Data Fraud Detection Architecture](bigdata_fraud_detection_architecture.svg)

### System Flow Details
1. **Data Ingestion & Streaming**: The replay producer publishes PaySim, Fraud Ecommerce or synthetic transactions to Kafka topic `transactions-data`. Each replay has an ID and configurable pace.
2. **Real-time Processing & ML Inference (PySpark)**:
   - **Layer 1: Redis Blacklist Check**: Refreshes the sender blacklist for each micro-batch. Dataset replays exclude this signal by default.
   - **Layer 2: Rule Engine**: Applies heuristic rules (e.g., specific transaction types like `TRANSFER`/`CASH_OUT` combined with high drain ratios).
   - **Layer 3: Machine Learning Models**: With `FRAUD_MODEL_SOURCES` enabled, a source-specific Random Forest drives alerts and an Autoencoder yields a separate reconstruction score. The rule supplies the decision when a model is unavailable. Redis blacklist matches can override the decision for API events.
3. **Storage Sink (Dual-Write Pattern)**:
   - **PostgreSQL**: Stores real-time transactions for immediate display on the Streamlit dashboard (~10k recent records).
   - **Delta Lake (SeaweedFS S3)**: Stores Parquet files and the Delta transaction log for batch analytics and time travel.
4. **Orchestration & MLOps (Apache Airflow)**:
   - **Daily Blacklist Refresh**: Pulls newly identified fraud accounts and updates the Redis cache.
   - **Weekly Model Retrain**: Evaluates PaySim and Ecommerce on chronological CSV windows, logs per-model metrics to MLflow, and publishes bundles that Spark reloads between batches.
   - **Daily Delta Compaction**: Runs `OPTIMIZE` and `VACUUM` queries to merge micro-batch parquet files and clean up history older than 7 days.
5. **Security & Manual Ingestion**: A secured **FastAPI** service provides a REST endpoint protected by API keys to inject individual transactions manually.

---

## Key Features

- **Real-Time Event Streaming**: Fault-tolerant streaming with Apache Kafka & Zookeeper.
- **Multilayered Fraud Detection**: Combines Redis blacklisting, rule-based filtering, and machine learning inference (Random Forest) in a unified PySpark Structured Streaming job.
- **Lakehouse Dual-Write**: Records each batch in Delta Lake on SeaweedFS and PostgreSQL, with retry identifiers for both sinks.
- **Orchestration**: Fully managed MLOps pipelines (retraining, caching, compaction) scheduled via Apache Airflow.
- **Visual Analytics**: Interactive Streamlit Dashboard showcasing real-time transaction speeds, alerts, search/filters, and aggregate statistics.
- **CI/CD Integration**: Pre-configured GitHub Actions for automated unit testing (security/vulnerabilities) and automated image deployment to `ghcr.io`.

---

## System Requirements

- **Docker** & **Docker Compose**
- **Git**
- **Python 3.10+** (if running local development/setup scripts)

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/nguyenkcr123/BigDataFraudDetection.git
cd BigDataFraudDetection
```

### 2. Add the Dataset (REQUIRED STEP)
Due to GitHub's file size limit (100MB max), the original dataset (`paysim.csv`) is **not included** in this repository.
1. Create a `data/` folder in the project root directory (at the same level as `README.md`).
2. Download the Paysim dataset from Kaggle (or your source) and save it as `paysim.csv` inside the `data/` folder.
3. Save the Fraud Ecommerce CSV as `data/Fraud_Data.csv`.

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in/configure your values. You can run the following commands to initialize required variables:
```bash
cp .env.example .env

# Generate Airflow Fernet key and write to .env
python3 -c "from cryptography.fernet import Fernet; print('AIRFLOW_FERNET_KEY=' + Fernet.generate_key().decode())" >> .env
```

### 4. Start the Containers
Build and run all Docker services in detached mode:
```bash
docker compose up -d --build
```
Use the lightweight Compose commands in the [thesis demo guide](THUC_NGHIEM_3_DATASET.md) when running the demonstration alongside other desktop applications.

### Trợ lý duyệt cảnh báo và XGBoost Ecommerce

Trong **Giao dịch** hoặc **Duyệt cảnh báo**, mở một hồ sơ rồi chọn **Hỏi trợ lý AI về giao dịch**. Qwen2.5 3B chạy bằng CPU qua Ollama trong mạng Docker. Lần chạy đầu cần Internet để tải mô hình khoảng 1,9 GB. Volume `demo_ollama` lưu mô hình cho lần sau. Trợ lý nhận điểm, lý do cảnh báo, câu hỏi và đóng góp SHAP khi tái tạo được điểm từ đúng phiên bản Random Forest. Người duyệt tự lưu kết luận.

Hồ sơ Ecommerce đủ dữ liệu hiển thị thêm điểm XGBoost tính theo yêu cầu. Trong **Kết quả mô hình → Fraud Ecommerce**, chọn số hồ sơ duyệt mỗi ngày để so sánh hai mô hình trên cùng các ngày kiểm thử. Mặc định là 20 hồ sơ/ngày. Sau khi cập nhật mô hình Ecommerce và dữ liệu huấn luyện, có thể tạo lại mô hình đối chiếu từ thư mục project:

```sh
docker compose -f docker-compose.demo.yml build streamlit
docker compose -f docker-compose.demo.yml run --rm --no-deps -v ./data:/training/data -w /training -e PYTHONPATH=/app streamlit python -m scripts.train_ecommerce_xgboost
```

### Trình diễn và duyệt cảnh báo

Vào **Kiểm tra từ CSV** để tải file mẫu PaySim hoặc kiểm tra tối đa 1.000 giao dịch chuyển khoản và rút tiền trong một file CSV UTF-8. Dashboard báo số dòng lỗi trước khi gửi lô qua Kafka và Spark. Kết quả được lưu trong PostgreSQL và có thể tải CSV hoặc mở từng hồ sơ. Gửi lại cùng nội dung dùng lại cùng mã lô và dòng đã lưu. Các lô tải lên hiển thị trên dashboard. Delta Lake và topic cảnh báo dùng cho luồng giao dịch thông thường.

Trong **Trình diễn**, bấm **Gửi giao dịch mẫu** và chờ nút **Mở hồ sơ vừa gửi**. Mỗi mẫu có mã theo dõi riêng. Trong hồ sơ, mở **Giao dịch liên quan** để tra tối đa 10 giao dịch trước đó có cùng tài khoản gửi hoặc nhận và cùng nguồn. Các bảng Giao dịch và Duyệt cảnh báo có nút tải CSV của trang đang hiển thị.

### Chạy dashboard trên VPS

Dùng Docker Compose với hai tệp bên dưới. Tạo bản ghi DNS trỏ về VPS và mở cổng 80, 443 cho Caddy cấp HTTPS. Đặt `FRAUD_PUBLIC_HOST` trong `.env` thành tên miền và cấu hình khóa API, mật khẩu PostgreSQL và Redis riêng cho máy chủ. Đặt `FRAUD_MODEL_SOURCES=paysim,ecommerce` khi đã đưa hai gói mô hình lên VPS.

```sh
docker compose -f docker-compose.demo.yml -f docker-compose.web.yml up -d --build
```

Dashboard cho phép thao tác trực tiếp. Nếu triển khai trên VPS, giới hạn truy cập ở mạng tin cậy hoặc đặt lớp xác thực trước dashboard.

Để gửi email từ hồ sơ cảnh báo, cấu hình `FRAUD_SMTP_HOST`, `FRAUD_SMTP_PORT` (mặc định 587), `FRAUD_SMTP_FROM`, `FRAUD_SMTP_TO` và, nếu máy chủ yêu cầu, `FRAUD_SMTP_USER` cùng `FRAUD_SMTP_PASSWORD`. Sau khi nạp lại môi trường Streamlit, người duyệt bấm **Gửi cảnh báo qua email** trong hồ sơ. SMTP dùng STARTTLS và gửi đến hộp thư cấu hình.

### 5. Initialize the Database & Train the Initial Model
The database schema is initialized on startup. The commands below initialize the historical blacklist and publish the first model bundles.
```bash
docker compose exec blacklist_loader spark-submit --master 'local[2]' jobs/blacklist_loader.py
docker compose exec trainer sh -ec 'python -m scripts.benchmark_fraud paysim --input data/paysim.csv --mlflow-uri "$MLFLOW_TRACKING_URI" && python -m scripts.benchmark_fraud ecommerce --input data/Fraud_Data.csv --mlflow-uri "$MLFLOW_TRACKING_URI"'
FRAUD_MODEL_SOURCES=paysim,ecommerce docker compose up -d transaction_consumer
```

---

## Port Matrix & Dashboards

Access the system UIs using the local URLs below:

| Dashboard / Service | Local URL | Default Credentials |
| :--- | :--- | :--- |
| **Streamlit Dashboard** | [http://localhost:8501](http://localhost:8501) | *None* |
| **Apache Airflow UI** | [http://localhost:8080](http://localhost:8080) | `admin` / `admin` |
| **MLflow Tracking Server** | [http://localhost:5050](http://localhost:5050) | *None* |
| **Kafdrop (Kafka Web UI)** | [http://localhost:9000](http://localhost:9000) | *None* |
| **FastAPI Health Endpoints** | [http://localhost:8000/docs](http://localhost:8000/docs) | *None* |

---

## Activating MLOps Pipelines in Airflow

1. Open the [Airflow UI](http://localhost:8080) and log in with credentials `admin / admin`.
2. You will see 3 pre-defined DAGs:
   - `blacklist_daily_refresh`: Refreshes the Redis blacklist.
   - `model_weekly_retrain`: Evaluates and publishes the PaySim and Ecommerce model bundles weekly.
   - `delta_daily_compaction`: Performs daily parquet optimization and log cleanup.
3. Toggle the switch to **Active** (left column) for each DAG to enable automatic scheduling.
4. Click the **Play** button (Trigger DAG) to run any of them manually.

---

## Stopping the System

To cleanly stop the containers and release system memory/CPU resources:
```bash
docker compose down
```
If you wish to remove the stored data volumes as well:
```bash
docker compose down -v
```
