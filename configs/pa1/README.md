# Config của PA1

| File | Nội dung |
|---|---|
| `pa1_base.yaml` | Stage 1: dữ liệu v2 (km), `baseline_mode: leeway_data`, energy hợp nhất + `gaussian_base`, κ_reg = 1, bộ loss đã dọn, chọn checkpoint theo val `loss_energy_distance` |
| `pa1_stage2_overrides.yaml` | Stage 2: bật dispersion head (gain 0.4 / 3.0 km), λ_POC = 1, λ_cov = 1.5, chọn checkpoint theo val `loss_total` |
| `ablation_EC_dispersion_only.yaml` | E-C: stage 2 chỉ bật dispersion head |
| `ablation_ED_losses_only.yaml` | E-D: stage 2 chỉ bật loss containment |

E-B (Gaussian) và E-E (không có vật lý) đặt qua tham số dòng lệnh của `scripts/pa1_run.py` (`--variant gaussian_latent`, `--baseline-mode none`).
Không config nào dùng `checkpoint_in` của v10: mọi lần chạy đều khởi tạo mới.
