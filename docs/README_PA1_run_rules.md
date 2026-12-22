# sar-drift-lbebm_PA1: chạy lại theo Phương án 1

Kế hoạch chi tiết: `docs/PA1_Ke_hoach_chi_tiet.md`. Kế hoạch chỉnh sửa bài: `docs/Ke_hoach_chinh_sua_v10.md`.

Ngày tạo: 03/12/2026.

## Mục tiêu
Số liệu trong bài phải đến từ đúng mô hình mà bài mô tả. Ba lỗi cần sửa:
1. **K1: forcing bằng 0.** Converter tìm biến `current_u`/`wind_u`, nhưng file OpenDrift đặt tên là `x_sea_water_velocity`/`x_wind`.
2. **K2: energy dùng để lấy mẫu chưa được huấn luyện.** Code đã sửa ngày 14/09 nhưng chưa chạy lại.
3. **K3–K7:** tọa độ tính bằng mét chưa chuẩn hóa (KL ≈ 10⁸), các loss không có tác dụng, bờ biển giả, công thức L_cover trong bài khác code.

## Chạy lại toàn bộ (từ thư mục này)
```
python scripts/pa1_build_dataset.py      # WP1
python scripts/pa1_audit_dataset.py      # G1
bash scripts/pa1_run_all.sh              # WP3 (PY=python mặc định)
python scripts/pa1_eval.py               # đánh giá trên val
```

## Cấu trúc thư mục

```
sar-drift-lbebm_PA1/
├── README_PA1.md            ← file này
├── RUN_LOG.md               ← nhật ký mỗi lần chạy (bắt buộc ghi)
├── src/ scripts/ tests/     ← code, sao từ bản gốc (commit trạng thái 08/10/2026)
├── configs/                 ← chuỗi config gốc cần thiết
│   └── pa1/                 ← config mới của PA1 (tạo ở WP1, WP2)
├── data/
│   ├── forcing/             ← current.nc (HYCOM), wind.nc (ERA5), wave.nc (không dùng)
│   └── opendrift_v2/        ← dữ liệu chuyển đổi lại (WP1, chưa có)
├── outputs/
│   ├── opendrift/raw_real_materialize/   ← 60 file .nc gốc của OpenDrift (đầu vào, KHÔNG sửa)
│   └── PA1/                 ← toàn bộ kết quả mới
├── archive_v10/             ← kết quả cũ làm ra số liệu trong bài v10 (chỉ đọc)
└── docs/                    ← các kế hoạch, ghi chú sửa lỗi energy
```

Lưu ý: `configs/opendrift_real_*.yaml` trỏ tới `data/opendrift/`. Thư mục này **cố ý để trống**, để không ai vô tình huấn luyện lại trên dữ liệu có forcing bằng 0.

## Quy tắc đánh giá — DỰ THẢO, nhóm cần duyệt trước khi chạy WP3
- Seed: 42, 43, 44. Chia dữ liệu 42/9/9 với **cùng case ID như v10**.
- Mọi mô hình huấn luyện **từ khởi tạo mới**, không dùng checkpoint pretrain cũ.
- Chọn checkpoint theo tập val: stage 1 theo `loss_energy_distance`, stage 2 theo `loss_total`. Áp dụng giống nhau cho mọi mô hình. (Đã dùng cho lần chạy 03–04/12.)
- Đánh giá với K = 128 mẫu (báo cáo kèm K = 16); M = 32 thành viên tham chiếu.
- Tập test **chỉ đánh giá một lần**, sau khi mọi lựa chọn ở trên đã chốt. Ghi ngày chốt vào đây: `04/12/2026` (xem mục "Kết quả điều chỉnh và quy tắc CHỐT").
- Bảng kết quả sinh tự động từ JSON. Không chép số bằng tay.

## Quy tắc điều chỉnh trên val — chốt 04/12/2026 08:30, TRƯỚC khi chạy quét
Mục đích: vùng tìm kiếm của mô hình đang hẹp hơn tham chiếu (A₈₀ ≈ 330 so với 471 km²). Chỉ dùng **val**; test vẫn kín.

1. **Quét stage 2** (khởi động từ checkpoint stage 1 của E-A, 3 seed). Các cấu hình nằm trong `configs/pa1/tune/`:
   - T0: cấu hình hiện tại (λ_POC 1, λ_cov 1.5, gain 0.4 / 3 km);
   - T1: λ_POC 2, λ_cov 3;
   - T2: λ_POC 4, λ_cov 6;
   - T3: gain ×2 (0.8 / 6 km);
   - T4: gain ×2, λ_POC 2, λ_cov 3;
   - T5: λ_POC 2, λ_cov 3, trọng số phạt vùng quá lớn 0.1 → 0.02.
2. **Tiêu chí chọn** (trung bình 3 seed, K = 128):
   - Điểm hiệu chỉnh độ phủ: CE = |POC₈₀ − POC₈₀^ref| + |POC₉₅ − POC₉₅^ref|, với POC^ref là độ phủ của chính ensemble tham chiếu (0.78 / 0.94).
   - Ràng buộc: lệch tâm ≤ 1.1 × T0 và ED_T ≤ 1.1 × T0.
   - Chọn cấu hình thỏa ràng buộc có CE nhỏ nhất. Nếu CE chênh dưới 0.01, chọn cấu hình có A₉₅ nhỏ hơn.
3. **Số epoch stage 1:** chạy E-A và E-B với 150 epoch. Dùng 150 nếu ED_T (val, stage 2 theo cấu hình T0) **giảm** so với bản 100 epoch quá độ lệch chuẩn giữa các seed; nếu không, giữ 100.
4. **Cấu hình chốt áp dụng cho mọi biến thể** (E-A…E-E), không chọn riêng cho từng mô hình.
5. **B3:** Transformer tất định (variant `deterministic`), stage 1 với loss đường trung bình (plan, mean, rec), cộng bootstrap residual từ train như B1, B2.
6. **E18:** dịch tâm theo residual điểm cuối trung bình trên val và nhân bán kính với κ_ℓ nhỏ nhất sao cho POC_ℓ trên val ≥ ℓ (ℓ = 0.8, 0.95). Fit trên val, chỉ báo cáo trên test.

## Kết quả điều chỉnh và quy tắc CHỐT — 04/12/2026 08:50 (trước khi mở test)
- Quét stage 2 trên val (trung bình 3 seed; chi tiết trong `outputs/PA1_tune/eval_val.md`):

  | Cấu hình | Lệch tâm | ED_T | POC₈₀ | POC₉₅ | A₈₀ | CE | Thỏa ràng buộc |
  |---|---|---|---|---|---|---|---|
  | T0 | 0.90 | 0.375 | 0.689 | 0.861 | 331 | 0.169 | có |
  | T1 | 1.50 | 0.444 | 0.738 | 0.900 | 399 | 0.080 | không |
  | T2 | 1.59 | 0.512 | 0.792 | 0.938 | 463 | 0.010 | không |
  | T3 | 1.28 | 0.413 | 0.712 | 0.877 | 357 | 0.130 | không |
  | T4 | 1.67 | 0.516 | 0.715 | 0.903 | 387 | 0.101 | không |
  | **T5** | **0.93** | **0.318** | **0.742** | **0.899** | **391** | **0.078** | **có** |

  → **Chọn T5**: λ_POC = 2, λ_cov = 3, κ_cov = 0.02 (`configs/pa1/final_stage2.yaml`).
- 150 so với 100 epoch stage 1 (E-A, stage 2 cấu hình T0): ED_T 0.356±0.051 so với 0.375±0.021. Mức giảm 0.019 nhỏ hơn độ lệch chuẩn → **giữ 100 epoch**.
- **Lần chạy chính thức:** `bash scripts/pa1_final.sh` → `outputs/PA1_final/` (máy cloud, CPU). Gồm E-A…E-E và B3, 3 seed, cấu hình trên.
- **Mở test đúng một lần** sau khi lần chạy chính thức xong: `PA1_OUT=outputs/PA1_final python scripts/pa1_eval.py --split test --unseal`. Số liệu trong bài lấy từ đây (bảng sinh bằng `scripts/make_tables_pa1.py`). Nếu chạy lại trên GPU (`scripts\pa1_final_gpu.bat`), đó chỉ là kiểm tra tái lập, không dùng để chọn lại.
- Ngày chốt quy tắc đánh giá: **04/12/2026**.

## Tiến độ
- [x] WP0 Chuẩn bị (thư mục, lưu trữ v10). Quy tắc ở trên vẫn cần nhóm duyệt trước khi mở test.
- [x] WP1 Sửa forcing, baseline Leeway, `data/opendrift_v2/` → cổng G1 đạt (xem `outputs/PA1/data_audit.md`)
- [x] WP2 Sửa mô hình và loss → cổng G2 đạt sau khi đổi κ_reg = 1 (xem `docs/PA1_WP1_WP2_thay_doi.md`)
- [x] WP3 Thí nghiệm E-A…E-E (3 seed), B1, B2 — đánh giá trên **val**; test vẫn kín. B3 chưa chạy.
- [x] WP4 Bảng, hình (tự sinh từ JSON) → cổng G3: E-A ≈ E-B (không nhất quán), cả hai hơn B2, B3, E-E
- [ ] WP5 Viết lại bài
- [ ] WP6 Kiểm tra cuối

## Môi trường
- Lần chạy 03–04/12/2026: máy cloud, CPU 2 nhân, Python 3.13, torch 2.15 (CPU), khoảng 1.6 s/epoch.
- Chạy lại trên máy nhóm: Python ____  torch ____  CUDA ____  GPU RTX A2000
- OpenDrift: 1.14.11 (chỉ cần khi sinh lại dữ liệu thô; PA1 **không** cần chạy lại OpenDrift)
- Chạy mọi lệnh từ thư mục `sar-drift-lbebm_PA1/`.
