# Landslide4Sense-2022: U-Net vs Dual-Branch DINOv3/DINOv2 Cross-Attention (R1–R7)

Repo mã nguồn tái lập hoàn chỉnh cho bài toán phân đoạn vùng sạt lở đất từ ảnh vệ tinh 14 kênh (**Landslide4Sense-2022**), đáp ứng đầy đủ các run **R1–R7**.

---

## 1. Quy ước chung & Kiến trúc

- **Dataset:** Landslide4Sense-2022 (`14 kênh: B1..B12 Sentinel-2, B13 Slope, B14 DEM`; `RGB = B4, B3, B2`), dùng chung split `train/val` (`seed=42`, `val_ratio=0.15`), chuẩn hóa từng kênh theo `mean/std` của tập train (`scripts/compute_stats.py`).
- **Tái lập công bằng:** Cùng `seed=42`, cùng số `epochs=30`, cùng augmentation hình học (Flip + Rotate 90°), cùng ngưỡng `0.5`, chọn `best.pth` theo **Val F1 (Landslide)**.
- **Dual-Branch Proposed Model (R3):**
  - Nhánh 1: **DINOv3 (freeze)** nhận ảnh RGB (resize `128→256`). *(Tự động fallback sang **DINOv2 `vit_base_patch14_dinov2.lvd142m`** với `img_size=252` nếu DINOv3 chưa có quyền tải trên Hugging Face.)*
  - Nhánh 2: **SmallMSCNN** nhận đa phổ + địa hình (`14 kênh` cho R3/R4/R6/R7, `12 kênh B1..B12` cho R5) ra token cùng lưới không gian với DINO.
  - Fusion: **Cross-Attention** (`Q = token RGB`, `K/V = token MS`) cho **R3/R5/R6/R7**, hoặc **Concat** cho **R4** → **SimpleConvDecoder**.

---

## 2. Cài đặt & Tải dữ liệu

```bash
pip install -r requirements.txt
kaggle datasets download -d tekbahadurkshetri/landslide4sense -p data/landslide4sense --unzip
python scripts/compute_stats.py \
  --img_dir data/landslide4sense/TrainData/img \
  --mask_dir data/landslide4sense/TrainData/mask \
  --seed 42 --output outputs/train_stats.json
```

> **Trên Google Colab / Kaggle GPU:** Mở trực tiếp `notebooks/run_landslide_dinov3_colab.ipynb` để chạy một lèo từ R1 đến R7.

---

## 3. Lệnh chạy chuẩn cho từng Run (R1–R7)

```bash
IMG_DIR=data/landslide4sense/TrainData/img
MASK_DIR=data/landslide4sense/TrainData/mask
STATS=outputs/train_stats.json
DINO=vit_small_patch16_dinov3.lvd1689m   # tự fallback sang vit_base_patch14_dinov2.lvd142m nếu chưa có quyền HF

# R1 — Baseline 1: U-Net ResNet-50 (14 kênh, Dice+BCE)
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type unet_resnet --backbone resnet50 --band_mode all_14 --loss dice_bce \
  --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R1_unet_14ch \
  --run_desc "Baseline 1: U-Net ResNet-50 (14ch)"

# R2 — Baseline 2: DINO (freeze) chỉ RGB (resize 128->256) + decoder đơn giản
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode rgb --img_size 256 --fusion_type none --freeze_backbone \
  --loss dice_bce --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R2_dino_rgb_only \
  --run_desc "Baseline 2: DINO (freeze) RGB + Decoder"

# R3 — Model đề xuất: DINO (freeze, RGB) + SmallMSCNN (14ch) + Cross-Attention
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode all_14 --img_size 256 --fusion_type cross_attn --freeze_backbone \
  --loss dice_bce --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R3_dino_ms14_cross_attn \
  --run_desc "Proposed: DINO (RGB) + MS-CNN (14ch) + Cross-Attn"

# R4 — Ablation fusion: thay Cross-Attention bằng Concat
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode all_14 --img_size 256 --fusion_type concat --freeze_backbone \
  --loss dice_bce --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R4_dino_ms14_concat \
  --run_desc "Ablation fusion: DINO (RGB) + MS-CNN (14ch) + Concat"

# R5 — Ablation đầu vào: nhánh MS chỉ nhận B1..B12 (bỏ Slope, DEM)
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode s2_12 --img_size 256 --fusion_type cross_attn --freeze_backbone \
  --loss dice_bce --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R5_dino_ms12_no_dem \
  --run_desc "Ablation input: DINO (RGB) + MS-CNN (12ch, no Slope/DEM)"

# R6 — Ablation loss: R3 với CE thay cho Dice+BCE
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode all_14 --img_size 256 --fusion_type cross_attn --freeze_backbone \
  --loss ce --epochs 30 --batch_size 16 --lr 3e-4 --seed 42 --exp_name R6_dino_ms14_ce_loss \
  --run_desc "Ablation loss: R3 with Cross-Entropy"

# R7 — Fine-tune 2 block cuối của DINO
python scripts/train.py --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS \
  --model_type dinov3 --backbone $DINO --band_mode all_14 --img_size 256 --fusion_type cross_attn --freeze_backbone \
  --unfreeze_last_k 2 --loss dice_bce --epochs 30 --batch_size 16 --lr 3e-4 --backbone_lr_mult 0.1 --seed 42 \
  --exp_name R7_dino_ms14_finetune2 --run_desc "Fine-tune last 2 DINO blocks + Cross-Attn"
```

### Lệnh đánh giá (Eval) độc lập từ `best.pth`
```bash
# Đánh giá lại trên đúng tập Val (dùng chung split seed=42)
python scripts/eval.py \
  --checkpoint outputs/R3_dino_ms14_cross_attn/best.pth \
  --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS --split val

# (Nếu có tập Test có nhãn) đổi --split all và trỏ --img_dir/--mask_dir sang thư mục test
```

### Xuất bảng tổng hợp & 8 ảnh dự đoán (4 đúng, 4 sai) cho mỗi Run
```bash
python scripts/aggregate_results.py --exp_root outputs
python scripts/visualize_errors.py --checkpoint outputs/R3_dino_ms14_cross_attn/best.pth \
  --img_dir $IMG_DIR --mask_dir $MASK_DIR --stats_path $STATS --num_each 4
```

---

## 4. Cấu trúc Output mỗi Run (`outputs/<tên run>/`)

- `config.yaml`: toàn bộ hyperparameter, seed, GPU, lệnh tái lập, `effective_backbone`.
- `train_log.csv` + `training_curves.png`: loss & val F1/IoU theo từng epoch.
- `metrics.json`: F1, IoU, Precision, Recall, Params (train/tổng), thời gian train, tên GPU.
- `best.pth`: checkpoint tốt nhất theo Val F1.
- `predictions/`: 4 ảnh đúng (`correct_1..4.png`), 4 ảnh sai (`failure_1..4.png`) và lưới tổng hợp (`predictions_grid.png`) dạng 3 cột `[RGB | Mask thật | Dự đoán]`.

---

## 5. Bảng tổng hợp kết quả thực nghiệm (Landslide4Sense-2022 Val, `seed=42`, `epochs=30`, `Tesla T4`)

| Run | Mô tả | Đầu vào | F1 | IoU | Precision | Recall | Params (train/tổng) | Thời gian train |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R1_unet_14ch` | Baseline 1: U-Net ResNet-50 (14ch) | 14ch (B1..B12 + Slope + DEM) | **73.93%** | **58.65%** | **74.89%** | 73.00% | 32.56M / 32.56M | 16.0 phút (Tesla T4) |
| `R2_dino_rgb_only` | Baseline 2: DINOv3 (freeze) RGB + Decoder | RGB (3ch: B4,B3,B2) | 57.61% | 40.46% | 57.07% | 58.17% | 0.56M / 22.14M | 8.7 phút (Tesla T4) |
| `R3_dino_ms14_cross_attn` | Proposed: DINOv3 (RGB) + MS-CNN (14ch) + Global Cross-Attn | 14ch (B1..B12 + Slope + DEM) | 58.46% | 41.30% | 58.22% | 58.70% | 3.01M / 24.59M | 12.5 phút (Tesla T4) |
| `R3p_cross_attn_local` | **Fix R3':** DINOv3 (RGB) + MS-CNN (14ch) + **Local Cross-Attn (r=1)** | 14ch (B1..B12 + Slope + DEM) | **67.48%** | 50.92% | 68.74% | 66.27% | 3.01M / 24.59M | 12.6 phút (Tesla T4) |
| `R4_dino_ms14_concat` | Ablation fusion: DINOv3 (RGB) + MS-CNN (14ch) + Concat | 14ch (B1..B12 + Slope + DEM) | 72.37% | 56.70% | 73.70% | 71.08% | 3.44M / 25.03M | 11.8 phút (Tesla T4) |
| `R5_dino_ms12_no_dem` | Ablation input (trên R3): MS-CNN 12ch (bỏ Slope/DEM) | Sentinel-2 (12ch: B1..B12) | 58.38% | 41.22% | 56.46% | 60.43% | 3.00M / 24.59M | 12.0 phút (Tesla T4) |
| `R6_dino_ms14_ce_loss` | Ablation loss: R3 với Cross-Entropy (CE) | 14ch (B1..B12 + Slope + DEM) | 58.07% | 40.92% | 67.65% | 50.87% | 3.01M / 24.59M | 12.1 phút (Tesla T4) |
| `R7_dino_ms14_finetune2` | Fine-tune 2 block cuối DINOv3 + Global Cross-Attn | 14ch (B1..B12 + Slope + DEM) | 62.27% | 45.21% | 60.62% | 64.00% | 6.55M / 24.59M | 13.5 phút (Tesla T4) |
| `R8_dino_ms12_concat` | **Ablation địa hình (trên R4):** Concat 12ch (bỏ Slope/DEM) | Sentinel-2 (12ch: B1..B12) | 69.45% | 53.20% | 70.66% | 68.28% | 3.44M / 25.03M | 11.1 phút (Tesla T4) |
| `R9_ms14_only` | **Ablation backbone:** Chỉ MS-CNN (14ch) + Decoder (không DINOv3) | 14ch (B1..B12 + Slope + DEM) | **73.59%** | **58.22%** | 73.68% | **73.51%** | **1.82M / 1.82M** | **9.4 phút (Tesla T4)** |

### Kết quả kiểm chứng nhánh MS (`scripts/check_ms_usage.py` — xáo trộn `roll(1, dims=0)`)

| Run | Normal F1 | Rolled MS F1 | Delta F1 | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| `R3_dino_ms14_cross_attn` | 58.46% | 49.09% | **-9.37%** | Chủ yếu đi qua đường tắt `q` (RGB), dùng MS yếu & nhiễu |
| `R4_dino_ms14_concat` | 72.37% | 7.14% | **-65.23%** | Phụ thuộc trực tiếp & rất mạnh vào nhánh MS + địa hình |

*(Tất cả R2–R8 đều sử dụng DINOv3 chính thức `vit_small_patch16_dinov3.lvd1689m`; các Run dùng `Dice+BCE` trừ R6 dùng `CE`; tập TestData gốc của Landslide4Sense-2022 không công bố nhãn nên mọi đánh giá được báo cáo công bằng trên cùng tập Validation 569 mẫu.)*


---

## 6. Thí nghiệm mở rộng R10 — DINOv3 SAT-493M (`exp/dinov3-sat493m`)

Nhằm kiểm chứng xem việc thay DINOv3 pre-train trên ảnh web (`LVD-1689M`) bằng bản pre-train chuyên biệt trên **493 triệu ảnh vệ tinh (`vit_large_patch16_dinov3.sat493m`)** kết hợp `Concat` và mở khóa 2 block cuối (`--unfreeze_last_k 2`) có xóa bỏ được domain gap hay không, thí nghiệm **R10** đã được chạy theo đúng quy ước chuẩn (`seed=42`, split `3.230/569`, 30 epochs, `Dice+BCE`, `Tesla T4`, `batch_size=8`):

| Run | Mô tả | F1 | IoU | Precision | Recall | Params (train/tổng) | Thời gian train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R1_unet_14ch` | Baseline 1: U-Net ResNet-50 (14ch) | **73.93%** | **58.65%** | 74.89% | 73.00% | 32.56M / 32.56M | 16.0 phút (Tesla T4) |
| `R9_ms14_only` | Chỉ MS-CNN 14ch + Decoder (không DINO) | 73.59% | 58.22% | 73.68% | **73.51%** | **1.82M / 1.82M** | **9.4 phút (Tesla T4)** |
| **`R10_dinov3_sat493m_concat_ft2`** | **DINOv3 SAT-493M (ViT-L) + Concat + FT-2** | **72.73%** | **57.14%** | **75.19%** | 70.42% | 40.68M / 318.57M | 44.6 phút (Tesla T4) |
| `R4_dino_ms14_concat` | DINOv3 Web `lvd1689m` (ViT-S) + Concat | 72.37% | 56.70% | 73.70% | 71.08% | 3.44M / 25.03M | 11.8 phút (Tesla T4) |
| `R7_dino_ms14_finetune2` | DINOv3 Web `lvd1689m` + Cross-Attn + FT-2 | 62.27% | 45.21% | 60.62% | 64.00% | 6.55M / 24.59M | 13.5 phút (Tesla T4) |

- **Kết luận R10:** R10 hội tụ rất nhanh ngay Epoch 1 (`65.27%` F1 vs `44–49%`) và đạt **Precision cao nhất toàn bảng (`75.19%`)**, giảm báo động giả rõ rệt; tuy nhiên trên ảnh patch $128 \times 128$ (10m/pixel), chi phí `318.57M` tham số (`44.6 phút`) vẫn chưa vượt qua `R1` (`73.93%`) và `R9` (`73.59%`).
- **Tài liệu & Kết quả R10:** Xem đầy đủ trong [BaoCao_KetQua_R10_DINOv3_SAT493M.pdf](BaoCao_KetQua_R10_DINOv3_SAT493M.pdf) và thư mục [outputs/R10_dinov3_sat493m_concat_ft2](outputs/R10_dinov3_sat493m_concat_ft2).
