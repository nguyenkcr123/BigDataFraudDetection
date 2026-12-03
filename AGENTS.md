# Quyết định model Ecommerce Checkout

- Nâng cấp nhánh Ecommerce Checkout lên **Champion 6-Backbone thuần model** (`checkout_pure_6backbone_champion`, **không dùng rule khi chấm điểm**), thay thế mức trần cũ của ensemble 60% CatBoost + 40% Random Forest.
- Kiến trúc gồm 6 backbone thuộc 5 họ thuật toán khác nhau trên không gian đặc trưng hình học 87 chiều (`scripts/checkout_features_v2.py`), huấn luyện kết hợp dữ liệu thật trước kỳ test cùng ~400.000 giao dịch sinh từ cơ chế phân phối gốc (`scripts/generate_checkout_data.py`, `sample_weight = 0.36`):
  - `catboost_sym` (10,66%): CatBoost Oblivious Trees (`depth=6`, `border_count=512`)
  - `catboost_lossguide` (16,24%): CatBoost Leaf-wise (`max_leaves=31`, `border_count=512`)
  - `xgboost_hist` (19,34%): XGBoost Hist bậc hai (`max_depth=5`, `max_bin=512`)
  - `lightgbm_highbin` (19,76%): LightGBM High-Bin (`num_leaves=25`, `max_bin=511`)
  - `random_forest_v2` (12,09%): Random Forest Bagging (`max_depth=18`, `max_features=0.35`)
  - `neural_plr_resnet` (21,91%): Mạng Deep Tabular `PLR-ResNet-GLU` (Periodic Fourier Embeddings + SwiGLU Residual Network, huấn luyện GPU/MPS và xuất trọng số thuần NumPy trong `scripts/checkout_neural_backbones.py` để suy luận không phụ thuộc PyTorch).
- Điểm đầu ra kết hợp thuần xác suất mô hình (`65% log-odds pooling + 35% linear probability pooling`, `logit_scale = 1.112156`). Bundle lưu tại `data/experiments/checkout-pure-champion-v1/checkout_pure_champion.joblib` (ngưỡng mặc định chọn theo F1 cực đại trên validation theo thời gian: `0.5645892668184029`). Báo cáo chi tiết nằm tại `data/experiments/checkout-pure-champion-v1/checkout_pure_champion_report.json`.
- Trên tập Checkout cuối theo thời gian gồm **59.939 giao dịch và 1.309 ca fraud**, Champion 6-Backbone thuần model đạt **AP = 0.86162**, **ROC-AUC = 0.97636**, bắt **970 ca với 45 báo nhầm** (`Precision = 95,57%`, `Recall = 74,10%`, `F1 = 83,48%`) — vượt trội Pareto (bắt nhiều fraud hơn đồng thời ít báo nhầm hơn) so với mọi phương án trước đó:
  - Ensemble 60/40 cũ (`checkout_ensemble_guarded.joblib`, ngưỡng `0.4742188536516528`): 954 ca bắt được / 47 báo nhầm (`AP = 0.85578`).
  - Thử nghiệm mở rộng CatBoost offline trước đó: 957 ca / 48 báo nhầm.
  - Candidate gắn thêm rule lịch sử (`checkout_hybrid.py`): 956 ca / 51 báo nhầm (955 ca ở 47 báo nhầm).
  - LightGBM Checkout cũ (`checkout.joblib`): 927 ca / 69 báo nhầm (`AP = 0.84151`).
  - Random Forest cũ + rule dự phòng Spark: 867 ca / 33–34 báo nhầm (`AP = 0.84191`).
- Khi đối chiếu ngang ngân sách báo nhầm trên tập test (không dùng rule):
  - Tại **34 báo nhầm**: Champion bắt **961 ca** (so với 941 ca của Ensemble 60/40 và 867 ca của Random Forest cũ + rule).
  - Tại **47 báo nhầm**: Champion bắt **974 ca** (so với 954 ca của Ensemble 60/40 và 955 ca của bản có rule).
  - Tại **69 báo nhầm**: Champion bắt **988 ca** (so với 927 ca của LightGBM cũ).
- Trên hai tập kiểm chứng tổng hợp 60.000 dòng hoàn toàn mới (seed độc lập), ở ngân sách 8 FP / 10.000 giao dịch hợp lệ (`46 FP`): Champion bắt **1.092/1.425 ca** (`AP = 0.8859`, so với 1.059 của Ensemble 60/40 và 1.000 của RF cũ) trên tập IID và **1.338/1.728 ca** (`AP = 0.8942`, so với 1.233 của Ensemble 60/40 và 1.178 của RF cũ) trên tập dịch chuyển cận biên khó.
- Huấn luyện lại và xuất báo cáo bằng `python -m scripts.checkout_pure_champion --workers 8`; chấm điểm CSV thuần model bằng `python -m scripts.checkout_pure_champion --score-only --input <in.csv> --score-output <out.csv>`.

## Lịch sử đối chứng về rule

- Giữ chính sách **chấm điểm thuần model (không dùng rule)** cho Checkout Champion.
- Các thử nghiệm rule lịch sử trước đây trên nền Ensemble 60/40 được lưu lại tại `scripts/checkout_hybrid.py` để tham khảo offline (tốt nhất trước đây chỉ đạt 956 ca / 51 báo nhầm, thấp hơn mức 970 ca / 45 báo nhầm của Champion thuần model).

## Kiểm thử trên nhiều bộ dữ liệu

- Chạy benchmark từ thư mục gốc bằng `python -m scripts.benchmark_multisource_ensemble checkout paysim fraud_ecommerce ieee_vesta` khi đã có dữ liệu, checkpoint cục bộ và các thư viện CatBoost, LightGBM.

- Giữ ensemble Checkout 60/40 đã chốt. So sánh trên Checkout, PaySim, Fraud Ecommerce và IEEE-CIS/Vesta nằm trong `data/experiments/multisource-ensemble-v1/multisource_summary.json`. Mỗi bộ dữ liệu dùng model và đặc trưng phù hợp với schema của nó.
- Hiệu chỉnh tỷ lệ và lớp điểm bổ sung chưa cho thấy lợi thế ổn định trên Checkout. Mở rộng phần CatBoost bằng một checkpoint nữa cho 957 ca bắt được và 48 báo nhầm, so với 954 ca và 47 báo nhầm của bản đã chốt. Giữ bản này làm thử nghiệm offline. Báo cáo nằm tại `data/experiments/multisource-ensemble-v1/checkout_catboost_diversity_report.json`.
