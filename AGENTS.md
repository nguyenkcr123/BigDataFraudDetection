# Quyết định model Ecommerce Checkout

- Dùng ensemble **60% CatBoost + 40% Random Forest** làm kiến trúc đã chốt cho nhánh Ecommerce Checkout. Các lượt làm việc sau dùng lại bundle đã huấn luyện và tiếp tục từ benchmark bên dưới. Chỉ mở lại vòng so sánh kiến trúc hoặc thử lại model soup khi người dùng yêu cầu.
- Bundle đã chốt nằm tại `data/experiments/checkout-ensemble-v1/checkout_ensemble_guarded.joblib`. Ngưỡng của ensemble độc lập là `0.4742188536516528`. File model và các báo cáo trong `data/` được lưu cục bộ theo `.gitignore`.
- Trên tập Checkout cuối theo thời gian gồm 59.939 giao dịch và 1.309 ca fraud, ensemble độc lập bắt 954 ca với 47 báo nhầm. LightGBM Checkout trước đó bắt 927 ca với 69 báo nhầm. Nguồn kết quả là `data/experiments/checkout-ensemble-v1/checkout_ensemble_guardrail_report.json`.
- Khi thử hiệu chỉnh cảnh báo hoặc bổ sung rule cho Checkout, giữ nguyên ensemble và dùng tập validation theo thời gian để chọn rule và ngưỡng. Đối chiếu với ensemble độc lập ở cùng ngân sách báo nhầm. Các kết quả hiện có dùng dữ liệu Checkout mô phỏng.

## Quyết định về rule

- Giữ **ensemble độc lập** làm phương án cảnh báo Checkout đã chốt. Rule thử nghiệm tốt nhất về validation trừ 0,10 điểm với người dùng đã có ít nhất ba giao dịch trước, từng thanh toán ít nhất hai lần cùng quốc gia và số tiền hiện tại không quá 1,5 lần trung bình trước đó.
- Trên tập cuối, rule này bắt 956 ca với 51 báo nhầm. Khi so ngang 47 báo nhầm, rule bắt 955 ca, thêm một ca so với ensemble độc lập. Kết quả giữa các cửa sổ theo thời gian chưa ổn định, nên rule này được lưu cho thử nghiệm offline.
- Mã chấm điểm nằm tại `scripts/checkout_hybrid.py`. Chính sách thử nghiệm và báo cáo nằm tại `data/experiments/checkout-hybrid-v2/checkout_hybrid_candidate.json` và `data/experiments/checkout-hybrid-v2/checkout_hybrid_report.json`. Khi chấm rule lịch sử, cung cấp CSV gồm cả các giao dịch trước kỳ cần chấm để tái tạo lịch sử. Các giao dịch cùng giây được xử lý như đồng thời.
- Đối chứng thêm trên cùng tập Checkout với Random Forest trong bundle Checkout cũ và rule dự phòng Spark cho kết quả 867 ca bắt được và 34 báo nhầm. Ensemble độc lập bắt 954 ca với 47 báo nhầm ở ngưỡng đã lưu. So ngang 34 báo nhầm trên tập test, ensemble bắt 941 ca. Rule cũ không khớp giao dịch Checkout nào. Báo cáo nằm tại `data/experiments/checkout-ensemble-v1/checkout_random_forest_legacy_rules_vs_ensemble.json`.

## Kiểm thử trên nhiều bộ dữ liệu

- Chạy benchmark từ thư mục gốc bằng `python -m scripts.benchmark_multisource_ensemble checkout paysim fraud_ecommerce ieee_vesta` khi đã có dữ liệu, checkpoint cục bộ và các thư viện CatBoost, LightGBM.

- Giữ ensemble Checkout 60/40 đã chốt. So sánh trên Checkout, PaySim, Fraud Ecommerce và IEEE-CIS/Vesta nằm trong `data/experiments/multisource-ensemble-v1/multisource_summary.json`. Mỗi bộ dữ liệu dùng model và đặc trưng phù hợp với schema của nó.
- Hiệu chỉnh tỷ lệ và lớp điểm bổ sung chưa cho thấy lợi thế ổn định trên Checkout. Mở rộng phần CatBoost bằng một checkpoint nữa cho 957 ca bắt được và 48 báo nhầm, so với 954 ca và 47 báo nhầm của bản đã chốt. Giữ bản này làm thử nghiệm offline. Báo cáo nằm tại `data/experiments/multisource-ensemble-v1/checkout_catboost_diversity_report.json`.
