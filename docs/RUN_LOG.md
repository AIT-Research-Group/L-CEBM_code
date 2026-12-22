# Nhật ký chạy PA1

Mỗi lần chạy ghi một dòng. Kết quả lưu trong `outputs/PA1/<mã>/`, kèm config đã resolve và history.

| Ngày giờ | Mã | Config | Seed | Ghi chú code | Kết quả chính | Người chạy |
|---|---|---|---|---|---|---|
| 03/12 23:45 | WP1 build + audit | scripts/pa1_build_dataset.py | – | pa1_dataset_builder.py | 13 kênh forcing đều biến thiên; nội suy khớp OpenDrift; baseline Leeway FDE 3.1–3.8 km |  |
| 03/12 23:50 | G2 smoke (κ_reg = 10⁻³) | pa1_base.yaml | 42 | – | Energy bão hòa ±1000, L_EBM 92% → **hủy**, đổi κ_reg = 1, gaussian_base = true |  |
| 04/12 00:05–00:55 | WP3: E-A, E-B, E-E, E-C, E-D | pa1_base + stage2 overrides | 42, 43, 44 | như trên | Xem outputs/PA1/KET_QUA_VAL.md (chỉ val) |  |
| 04/12 00:57 | Đánh giá val | scripts/pa1_eval.py --split val | – | K = 128 | eval_val.md |  |
| 04/12 09:17 | **Test: đã mở một lần** (outputs/PA1_final) | | | | |  |


## 04/12/2026 — điều chỉnh trên val, lần chạy chính thức, mở test
- 08:16–08:49: quét stage 2 (T0–T5) → chọn T5; thử 150 epoch → giữ 100; B3 thử trên val. Quy tắc và kết quả ghi trong README_PA1.md trước khi mở test.
- Sửa `src/losses/total_objective.py`: bỏ các số hạng có λ = 0 khỏi đồ thị (tránh NaN-gradient ở B3 tất định). Kết quả với λ ≠ 0 không đổi.
- Thêm: `scripts/pa1_final.sh`, `pa1_final_gpu.bat`, `make_tables_pa1.py`, `pa1_figures.py`, `fill_numbers_pa1.py`, `pa1_timing.py`; E18 và B3 trong `pa1_eval.py`; `--overrides` và nhiều file `--stage2-overrides` trong `pa1_run.py`.
- 08:49–09:16: lần chạy chính thức `outputs/PA1_final` (cloud CPU, 2 luồng song song).
- Test được mở một lần (04/12/2026 09:17). Bảng: `outputs/PA1_final/tables_test.tex`; hình: `outputs/PA1_final/figures/`.
