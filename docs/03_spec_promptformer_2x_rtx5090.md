# ĐẶC TẢ KỸ THUẬT (SPECIFICATION): TÁI LẬP CHUẨN & CẢI TIẾN PROMPTFORMER TRÊN `2× NVIDIA RTX 5090` (BENCHMARK `WSJ0-2MIX`)

> **Phiên bản:** `v1.0`  
> **Hạ tầng mục tiêu:** `2 × NVIDIA GeForce RTX 5090 (32 GB GDDR7 VRAM/card, Kiến trúc Blackwell sm_120)` — Máy chủ **Linux Ubuntu 22.04/24.04 LTS** (tương thích đa nền tảng Windows/Linux).  
> **Codebase nền:** Mở rộng trực tiếp trên nền *Clean-Room* [`sepre_project/`](../sepre_project/) (đã kiểm chứng tương đương số học `< 1e-7` với trọng số chính thức `SepReformer_Base_WSJ0/epoch.0180.pth`).  
> **Repo tham khảo (Chỉ đọc / Read-Only):** `references/SepReformer` và `references/PromptFormer` (commit `ffe4c81`).  
> **Tập dữ liệu benchmark nghiệm thu chính:** **`WSJ0-2mix`** (`8 kHz`, chế độ `min` $\rightarrow$ cắt phân đoạn ngoại tuyến `min_segment`: **`26,038` tr / `6,546` cv / `3,000` tt**, không dùng Dynamic Mixing).

---

## 0. TỔNG QUAN DỰ ÁN & TIÊU CHÍ NGHIỆM THU (`>= +0.10 dB`)

### 0.1. Bối cảnh và Mục tiêu
Bản thảo **PromptFormer-B** hiện tại mới đạt **$23.45\text{ dB}$ SI-SNRi** (và bản tái lập `A0` cũ của nhóm trước đó chỉ đạt **$23.26\text{ dB}$**) trên `WSJ0-2mix`, thấp hơn từ **$0.35$ đến $0.54\text{ dB}$** so với **SepReformer-B công bố ($23.8\text{ dB}$)** và thấp hơn **$0.15\text{ dB}$** so với ngưỡng tái lập độc lập (**FLASepformer: $23.6\text{ dB}$**).

Với việc chuyển sang máy chủ **`2 × RTX 5090`** và đã có đầy đủ bộ dữ liệu bản quyền **`WSJ0-2mix`**, mục tiêu của đặc tả này gồm hai vế bắt buộc:
1. **Triệt tiêu 100% các lỗi sai lệch kỹ thuật** trong pipeline cũ của PromptFormer (đặc biệt là **thiếu phân đoạn `min_segment`**, **kích hoạt `ReduceLROnPlateau` quá sớm ngay sau warmup**, **`DataParallel` làm hỏng thống kê `BatchNorm1d` ở batch 2**, **không crop tập `valid`**, và **hàm loss/kiến trúc lệch với paper**).
2. **Triển khai cấu trúc thực nghiệm 2 tầng (`A1` + `B1/B2/B3`)** trên cùng codebase `sepre_project/` để vừa kiểm chứng khả năng phục hồi của PromptFormer v1 (`A1`), vừa đưa bản nâng cấp **Frame-wise Prompt-FiLM v2 (`B1`/`B3`)** vượt ngưỡng tối thiểu **`+0.10 dB` SI-SNRi so với SepReformer-B (`A0`)**.

### 0.2. Điều kiện Nghiệm thu Cổng Thành công (Success Acceptance Criteria)
Mọi đánh giá phải được thực hiện trên cùng `3,000` câu `tt` của `WSJ0-2mix (8 kHz min)` với `batch_size = 1`, độ dài đầy đủ không cắt, sử dụng **cùng quy tắc chọn checkpoint** (`best_valid` hoặc `epoch_0200`; `avg_last5` phải báo cáo thành dòng riêng) và **cùng cấu hình phần cứng `tf32: true`**:

| Cổng | Cấu hình / Điều kiện | Ngưỡng Đạt (Pass Gate) | Ghi chú Thống kê |
| :--- | :--- | :--- | :--- |
| **Gate 0 (Pre-flight)** | Dữ liệu `min_segment` + `epoch.0180.pth` gốc | `26,038 / 6,546 / 3,000` khóa khớp 100% `.scp` gốc; Zero-shot `tt` $\approx 23.8\text{ dB}$ | Chứng minh 0 lỗi dữ liệu & 0 lỗi metric |
| **Gate 1 (Baseline `A0`)** | `A0_sepreformer_b` (2 seeds: `42`, `123`) | $\overline{\text{SI-SNRi}}(A_0) \ge \mathbf{23.60\text{ dB}}$ | Không đạt Gate 1 $\rightarrow$ Dừng toàn bộ nhánh sau để điều tra |
| **Gate 2 (Early Gate Ep.100)** | `B1` / `A1` (`seed=42`) tại `epoch_0100.pth` | $\text{SI-SNRi}_{100}(B_1) - \text{SI-SNRi}_{100}(A_0) \ge \mathbf{+0.10\text{ dB}}$ | Kiểm tra sớm trước khi chạy hết 200 epochs & seed thứ 2 |
| **Gate Thành công (Final)** | Best PromptFormer (`B1` hoặc `B3`) vs `A0` tái lập ($\ge 2$ seeds) | **1.** $\overline{\text{SI-SNRi}}(\text{PromptFormer}) - \overline{\text{SI-SNRi}}(A_0) \ge \mathbf{+0.10\text{ dB}}$<br>**2.** **Paired t-test theo utterance** ($N = 3,000$ câu `tt`): $p < 0.05$<br>**3.** Mục tiêu phấn đấu tuyệt đối: $\ge \mathbf{23.90\text{ dB}}$ | Báo cáo `mean ± std` theo seed, cộng $\Delta$ SI-SNRi & SDRi |

---

## 1. GIẢI PHẪU TOÀN DIỆN 8 NGUYÊN NHÂN LỆCH ĐIỂM TRONG `PROMPTFORMER` CŨ

Qua kiểm toán trực tiếp mã nguồn `references/PromptFormer` (commit `ffe4c81`) đối chiếu với `references/SepReformer/models/SepReformer_Base_WSJ0` và tài liệu lộ trình [01_roadmap_sepreformer_promptformer.md](./01_roadmap_sepreformer_promptformer.md), toàn bộ khoảng cách hiệu năng bắt nguồn từ **8 sai lệch kỹ thuật sau** (không phải do ý tưởng cốt lõi yếu):

| STT | Hạng mục | `SepReformer` Chính thức | `PromptFormer` Cũ (`ffe4c81`) | Hậu quả Định lượng | Giải pháp Bắt buộc trong `sepre_project/` |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Phân đoạn `min_segment`** | `tr`: **`26,038`** câu, `cv`: **`6,546`** câu (cắt câu $>6\text{ s}$ thành đoạn $4\text{ s}$). | `tr`: **`20,000`** câu, `cv`: **`5,000`** câu (`prepare_wsj0_2mix_manifests.py`). | Thiếu **$23.2\%$ bước cập nhật/epoch** (`10,000` vs `13,019`); bỏ phí phần đuôi các câu $>6\text{ s}$ (trên Libri2Mix mất tới $64.4\%$: `13,900` vs `39,077`). | Dùng `src/data/segment_prep.py` tái tạo chính xác `26,038 / 6,546 / 3,000` và kiểm định khớp 100% khóa `.scp` gốc. |
| **2** | **Lịch `ReduceLROnPlateau`** | Chỉ bước scheduler **sau Epoch 50** (`start_scheduling: 50`). | Bước scheduler **ngay sau `warmup_steps = 1,000`** (ngay cuối Epoch 1!) tại `engine.py:338-343`. | Mọi dao động nhỏ trên `valid` ở Epoch $1\dots 50$ đều làm giảm LR vĩnh viễn (`factor=0.8, patience=2`). | Khoá cứng `lr = 1.0e-3` từ sau warmup đến hết Epoch 50 (`start_scheduling_epoch: 50`). |
| **3** | **Chế độ Multi-GPU** | Đánh chỉ mục single-GPU (`gpuid: "0"`) giữ vật lý `batch_size = 2`. | `nn.DataParallel` khi `len(device_ids) > 1` với `batch_size = 2` (`engine.py:85-86`). | Chia `batch_size = 2` xuống **`1` mẫu/GPU**, phá huỷ `BatchNorm1d` tại `26` lớp `CLA` (`256ch`) và `4` lớp `DownConv` (`128ch`). | **Cấm `DataParallel` & DDP tổng batch 2.** Mỗi RTX 5090 chạy 1 job độc lập với vật lý `batch_size = 2`. |
| **4** | **Crop `valid` & Metric Scheduler** | Crop cả `tr` và `cv` về `32,000` mẫu (`partition != "test"`); scheduler theo dõi `valid_time_loss`. | Chỉ crop `train` (`partition != "train"` tại `datasets.py:86`); `valid` để nguyên dài không crop. | Phân phối độ dài `valid` bị lệch và biến thiên mạnh giữa các batch padding khi tính loss điều phối LR. | Giữ logic `partition != "test"` của `SepReformer`: crop `max_len = 32,000` cho **cả `train` và `valid`**, theo dõi `valid_time_loss`. |
| **5** | **Lỗi `time_gate` & Tính tĩnh của `PromptSpeakerSplit`** | `FixedConvSplit` biến đổi cục bộ trên từng khung $t$. | `attention = softmax(scores, dim=-1)` chuẩn hoá **theo trục $T_r$**; `time_gate = 1 + mean_n(Attn)` (`modules.py:471-478`). | $\sum_t \text{Attn}_{n,t} = 1 \implies \mathbb{E}_t[\text{time\_gate}] = 1 + 1/T_r \approx 1.0005$ (gần như hằng số `1.0`); $\gamma, \beta$ bất biến thời gian. | Giữ `A1` nguyên bản để đối chứng giả thuyết data/LR; triển khai **`FrameWisePromptFiLM_v2` (`B1`/`B3`)** sinh $\gamma_j(t), \beta_j(t)$ theo từng frame. |
| **6** | **Hàm `Aux Loss` & Thiếu `clamp(scale)`** | 1 độ phân giải `512/128`, `scale = clamp(scale, min=1e-2)` (`criterions.py:163`). | `MultiResolutionSTFTLoss` 3 độ phân giải (`256/512/1024`), **không có `clamp(scale)`** (`losses.py:137-138`); paper lại mô tả `Scale-Aware Loss` (`SC + Log-Mag`). | Khi `scale <= 0` ở epoch đầu, `scale * target` bị đảo dấu hoặc triệt tiêu về `0`; đồng thời không cô lập được biến số kiến trúc vs loss. | Các cấu hình chính (`A0, A1, B1, B2, B3`) dùng chung `PITMagSISNRLoss (512/128)` có `clamp(min=1e-2)`; tách loss khác sang nhánh ablation `A2`. |
| **7** | **Khối Split thừa `+263,680` & Đếm sai MACs** | `14,147,840` inference / `14,691,584` total; `20.00 G MACs/s` (1s inf). | Bản thảo ghi `A0 = 45.0 G/s` (thực ra là **2s + aux heads** = `44.7 G`) và `14.955M` (dư đúng `263,680` = 1 `FixedConvSplit`). | Gây hiểu nhầm PromptFormer đắt gấp `2.2×` trong khi `A1` thực chất chỉ tốn **`19.28 G MACs/s`** (1s inf). | Dùng 1 instance `self.splitter` dùng chung cho 4 skip + bottleneck; đo bằng `src/utils/profiler.py` chuẩn 1s inference. |
| **8** | **Checkpoint muộn & Bug `SepReformer` gốc** | `SepReformer` lỗi `self.wandb_run` và reset `valid_loss_best` trong vòng lặp epoch. | `PromptFormer` đặt `checkpoint_start_epoch: 130` (không lưu gì trước Ep.130). | Mất toàn bộ tiến trình nếu crash trước Ep.130, hoặc crash ngay cuối Ep.1 như `SepReformer` gốc. | `CheckpointManager` lưu atomic `last.pth` mỗi epoch + `best_valid.pth` + rolling 5 cuối + milestones `[100, 180]`. |

---

## 2. ĐẶC TẢ CHUẨN HOÁ TUYỆT ĐỐI PIPELINE DỮ LIỆU `WSJ0-2MIX` (KHỚP BIT-FOR-BIT VỚI `SEPREFORMER`)

> **Mục tiêu tuyệt đối của mục này:** Đảm bảo không còn bất kỳ sự sai khác nào về phân đoạn WAV, số lượng mẫu mỗi epoch, cắt stride, cropping `train`/`valid` hay padding batch so với thực nghiệm chuẩn công bố `23.8 dB` của `SepReformer`.

### 2.1. Định dạng Dữ liệu Nguồn (`wsj0_2mix_wav8k_min`)
Dữ liệu gốc `WSJ0-2mix` đưa vào hệ thống phải là phiên bản **`8 kHz`, chế độ `min` (cắt theo câu ngắn hơn trong cặp trộn)**, định dạng sóng tuyến tính `PCM_16` mono với cấu trúc thư mục chuẩn:

```text
data/
├── wsj0_2mix_wav8k_min/               # Dữ liệu gốc 8 kHz min (tr: 20,000 | cv: 5,000 | tt: 3,000)
│   ├── tr/{mix,s1,s2}/*.wav
│   ├── cv/{mix,s1,s2}/*.wav
│   └── tt/{mix,s1,s2}/*.wav
└── wsj0_2mix_min_segment/             # Sinh bởi segment_prep.py (tr: 26,038 | cv: 6,546)
    ├── tr/{mix,s1,s2}/*.wav
    └── cv/{mix,s1,s2}/*.wav
```

* **Yêu cầu toàn vẹn đầu vào:** Mọi cặp file `(mix, s1, s2)` có cùng tên `<stem>.wav` phải có sampling rate đúng `8,000 Hz` và số mẫu bằng nhau tuyệt đối (`len(mix) == len(s1) == len(s2)`).

### 2.2. Thuật toán Phân đoạn Ngoại tuyến `min_segment` (`src/data/segment_prep.py`)
Tái hiện chính xác 100% logic của script MATLAB gốc `references/SepReformer/data/dataset_making_scripts/mix_segments_wsjmix_8k.m`:

* **Phạm vi áp dụng:** **CHỈ phân đoạn hai tập `tr` và `cv`. Tập `tt` (`3,000` câu) tuyệt đối giữ nguyên bản gốc không cắt.**
* **Tham số cắt:**
  * Độ dài đoạn cắt: $C = 4 \times f_s = 32,000$ mẫu ($4.0\text{ s}$ ở $8\text{ kHz}$).
  * Ngưỡng độ dài tối đa giữ nguyên: $M = 6 \times f_s = 48,000$ mẫu ($6.0\text{ s}$ ở $8\text{ kHz}$).
* **Công thức chia đoạn cho một câu có $L$ mẫu:**
  1. Nếu $L \le 48,000$: giữ nguyên 1 file duy nhất `<stem>.wav` tương ứng lát cắt $[0, L)$.
  2. Nếu $L > 48,000$: đặt $K = \lfloor L / 32,000 \rfloor$.
     * Các đoạn $i = 1, \dots, K - 1$: cắt đoạn $[ (i-1)\cdot 32000,\; i \cdot 32000 )$, lưu thành `<stem>_seg_{i}.wav`.
     * Điều kiện biên cuối (giữ nguyên phép cộng `+ 1` đặc trưng của chỉ số 1-based trong MATLAB gốc):
       * Nếu $(L - (K - 1)\cdot 32000 + 1) \le 48,000$: gộp toàn bộ phần dư vào đoạn thứ $K$ tại $[ (K-1)\cdot 32000,\; L )$, lưu `<stem>_seg_{K}.wav`.
       * Ngược lại ($(L - (K - 1)\cdot 32000 + 1) > 48,000$): tách thêm 1 đoạn cuối $[ K\cdot 32000,\; L )$, tạo đủ $K+1$ đoạn (`_seg_{K}` và `_seg_{K+1}`).

**Bảng kiểm thử điều kiện biên (Boundary Verification):**

| Độ dài $L$ (mẫu) | Giá trị $K = \lfloor L / 32000 \rfloor$ | Biểu thức kiểm tra MATLAB | Kết quả các lát cắt `[start, end)` |
| :---: | :---: | :--- | :--- |
| `48,000` | — | $L \le 48,000$ | `[0, 48000)` (`1` file nguyên bản) |
| `48,001` | `1` | $48001 - 0 + 1 = 48002 > 48000$ | `_seg_1`: `[0, 32000)`, `_seg_2`: `[32000, 48001)` |
| `79,999` | `2` | $79999 - 32000 + 1 = 48000 \le 48000$ | `_seg_1`: `[0, 32000)`, `_seg_2`: `[32000, 79999)` |
| `80,000` | `2` | $80000 - 32000 + 1 = 48001 > 48000$ | `_seg_1`: `[0, 32000)`, `_seg_2`: `[32000, 64000)`, `_seg_3`: `[64000, 80000)` |

* **Định dạng lưu WAV:** Đọc và ghi bằng `soundfile` ở chế độ `dtype="int16"`, `subtype="PCM_16"` để bảo toàn bit-for-bit giá trị lượng tử 16-bit không suy hao hay tái chuẩn hoá đỉnh.

### 2.3. Chuẩn Manifest `.scp` & Kiểm định Khóa 1-đối-1 (`Gate 0.1`)
Sau khi phân đoạn, sinh 9 file manifest vào `sepre_project/manifests/wsj0_2mix/`:
* `tr_mix.scp`, `tr_s1.scp`, `tr_s2.scp` $\rightarrow$ bắt buộc đúng **`26,038`** dòng (sắp xếp theo tên file, format `<filename.wav> <abs_posix_path>`).
* `cv_mix.scp`, `cv_s1.scp`, `cv_s2.scp` $\rightarrow$ bắt buộc đúng **`6,546`** dòng.
* `tt_mix.scp`, `tt_s1.scp`, `tt_s2.scp` $\rightarrow$ bắt buộc đúng **`3,000`** dòng (trỏ thẳng vào `data/wsj0_2mix_wav8k_min/tt/`).

> **Lệnh chạy & Kiểm định đối chứng (bắt buộc PASS trước khi train):**
> ```bash
> python src/data/segment_prep.py \
>   --input-root ../data/wsj0_2mix_wav8k_min \
>   --output-root ../data/wsj0_2mix_min_segment \
>   --manifest-dir manifests/wsj0_2mix \
>   --fs 8000 \
>   --verify-official-scp ../references/SepReformer/data/scp_ss_8k
> ```
> Hệ thống kiểm tra khẳng định tập hợp khóa của 9 file `.scp` khớp **100.00%** (`set(ours_keys) == set(official_keys)`) với `references/SepReformer/data/scp_ss_8k`.

### 2.4. Đặc tả Online DataLoader, Cắt Stride-4, Cropping & Collate (`src/data/dataset.py`)
Mọi thí nghiệm (`A0, A1, B1, B2, B3, A2`) dùng chung **duy nhất 1 class `SeparationDataset` và `collate_separation_batch`**:

1. **Đọc sóng âm:** `sf.read(..., dtype="float32")`, xác thực `fs == 8000`, chuẩn mono 1D tensor `torch.float32`.
2. **Làm tròn xuống bội số Stride Encoder (`stride = 4`):** Áp dụng trên **cả `train`, `valid`, `test`**:
   $$\text{remains} = L \bmod 4; \quad \text{nếu } \text{remains} \ne 0 \implies \text{cắt } \texttt{[: -remains]} \text{ trên cả } \text{mix}, s_1, s_2.$$
   *(Đảm bảo đầu ra của `AudioDecoder(ConvTranspose1d, k=16, s=4)` khớp chiều dài chính xác với `AudioEncoder(Conv1d, k=16, s=4)` mà không lệch pha khung.)*
3. **Random / Deterministic Cropping về `max_len = 32,000` (4 giây):**
   * **Với `partition in {"train", "valid"}`:** Nếu $L > 32,000$ (tức các đoạn nằm trong khoảng $(4\text{ s}, 6\text{ s}]$ của `min_segment`), cắt đồng bộ một cửa sổ liên tiếp $32,000$ mẫu `[start : start + 32000]` cho cả `mix`, `s1`, `s2`.
     * *Tuỳ chọn chuẩn hoá `valid`:* Mặc định dùng random crop giống hệt `SepReformer/dataset.py:153-157`. Tuy nhiên, do `ReduceLROnPlateau` rất nhạy với dao động `valid_time_loss`, Spec hỗ trợ cờ tuỳ chọn `dataset.valid.deterministic_crop: true|false` (khi bật `true`, cố định `start = hash_seed(seed, key) % (L - 32000 + 1)` cho `valid` và **phải giữ cùng giá trị cờ này cho cả `A0` lẫn mọi mô hình `PromptFormer`**).
   * **Với `partition == "test"`:** **Không crop**, giữ nguyên 100% độ dài gốc (sau bước chia hết cho 4) và chạy với `batch_size = 1`.
4. **Collate Function (`collate_separation_batch`):**
   * Sắp xếp các mẫu trong batch theo thứ tự **giảm dần** `num_sample` (`reverse=True`), khớp `SepReformer/dataset.py:56`.
   * Zero-pad bằng `torch.nn.utils.rnn.pad_sequence(..., batch_first=True)` cho `mixture` `[B, T_max]` và từng nguồn `[B, T_max]`.
   * Lưu ý: Vì số mẫu của `tr` (`26,038`) và `cv` (`6,546`) đều chẵn nên với `batch_size = 2`, **100% mini-batch đều có đúng 2 câu** (`13,019` batches train/epoch và `3,273` batches valid/epoch), tuyệt đối không xảy ra batch size `1` làm nhiễu `BatchNorm1d`. Đối với các tập mở rộng khác (nếu tổng mẫu lẻ), bắt buộc ép `drop_last = true` cho `train`.
5. **Chốt chặn bảo vệ `BatchNorm1d`:** `build_dataloaders()` ném ngoại lệ `ValueError` ngay khi khởi động nếu `dataloader.batch_size != 2`.

---

## 3. ĐẶC TẢ LỊCH HUẤN LUYỆN, OPTIMIZER & HỆ THỐNG HÀM MẤT MÁT

### 3.1. Quỹ đạo Learning Rate & Optimizer (Thống nhất 100% giữa `A0` và `PromptFormer`)
* **Optimizer:** `AdamW`, `lr = 1.0e-3`, `betas = (0.9, 0.999)`, `weight_decay = 1.0e-2`.
* **Gradient Clipping:** `clip_grad_norm_(model.parameters(), max_norm=5.0)` trên toàn bộ tham số.
* **Quỹ đạo Learning Rate 3 pha:**
  1. **Pha 1 — Warmup tuyến tính (Epoch `1`, trong `1,000` bước đầu):**
     $$\text{lr}(t) = \text{lr}_{\text{base}} \cdot \min\left(1,\; \frac{t}{1000}\right), \quad t \in [1, 13019].$$
  2. **Pha 2 — Khoá cứng Full LR (Epochs `2` $\rightarrow$ `50`):**
     Giữ cố định $\text{lr} = 1.0 \times 10^{-3}$. **Cấm gọi `plateau_scheduler.step(...)`** khi `epoch <= 50` (tương ứng $50 \times 13,019 = 650,950$ bước cập nhật).
  3. **Pha 3 — Giảm thích ứng trên Validation (`epoch > 50`, tức từ cuối Epoch `51` $\rightarrow$ `200`):**
     Gọi `ReduceLROnPlateau(mode="min", factor=0.8, patience=2, min_lr=1.0e-10)` với đầu vào là **`valid_time_loss`** (`PITTimeSISNRLoss` trên tập `cv`).

### 3.2. Hàm Mất mát Chính (Khoá cứng cho `A0`, `A1`, `B1`, `B2`, `B3`)
Để chứng minh mọi chênh lệch $\Delta\text{SI-SNRi}$ đến thuần tuý từ kiến trúc mô hình, các cấu hình `A0, A1, B1, B2, B3` dùng chung hàm mất mát `sepreformer_multistage` trong `src/losses/pit_sisnr.py`:

1. **Main Time-Domain Loss (`PITTimeSISNRLoss`, ngưỡng cắt $\tau = 30.0\text{ dB}$, $\epsilon = 10^{-8}$):**
   Với $\tilde{s} = s - \bar{s}$ và $\tilde{\hat{s}} = \hat{s} - \bar{\hat{s}}$, hình chiếu tỷ lệ $\alpha = \frac{\langle \tilde{\hat{s}}, \tilde{s} \rangle}{\Vert \tilde{s}\Vert_2^2 + \epsilon}$:
   $$\ell_{\text{time}}(\hat{s}, s) = \max\left(-30.0,\; -20\log_{10}\left(\epsilon + \frac{\Vert \alpha \tilde{s}\Vert_2}{\Vert \tilde{\hat{s}} - \alpha \tilde{s}\Vert_2 + \epsilon}\right)\right).$$
   Tìm hoán vị $\pi^* \in \mathcal{P}_J$ tối thiểu tổng $\sum_{j=1}^{J} \ell_{\text{time}}(\hat{s}_j, s_{\pi(j)})$ trên từng câu.

2. **Auxiliary STFT-Magnitude Loss (`PITMagSISNRLoss`, 1 độ phân giải `512/128`, $\epsilon = 10^{-12}$):**
   Dùng `STFTConv1d` (`frame_length = 512`, `frame_shift = 128`, cửa sổ Hann chuẩn hoá năng lượng nhân $\sqrt{2/3}$). Với mỗi cặp $(j, k)$:
   $$\text{scale} = \operatorname{clamp}\left(\frac{\langle \tilde{\hat{s}}_j, \tilde{s}_k \rangle}{\Vert \tilde{s}_k\Vert_2^2 + \epsilon},\; \min = 10^{-2}\right), \quad s' = \text{scale} \cdot \tilde{s}_k,$$
   $$\ell_{\text{mag}}^{(r)}(\hat{s}_j, s_k) = -20\log_{10}\left(\epsilon + \frac{\Vert |\text{STFT}(s')|\Vert_F}{\Vert |\text{STFT}(\tilde{\hat{s}}_j)| - |\text{STFT}(s')|\Vert_F + \epsilon}\right),$$
   và lấy PIT độc lập trên từng tầng giải mã trung gian $r \in \{1, 2, 3, 4\}$. *(Lưu ý: `torch.clamp(scale, min=1e-2)` là chi tiết cực kỳ quan trọng từ `SepReformer/criterions.py:163` để tránh suy biến $s' \to 0$ hoặc đảo dấu biên độ ở các epoch đầu.)*

3. **Tổng hợp hàm mất mát theo Epoch $e$:**
   $$\mathcal{L}_{\text{total}}(e) = \frac{1}{J}\left[\big(1 - \alpha(e)\big)\mathcal{L}_{\text{main}} + \frac{\alpha(e)}{R}\sum_{r=1}^{R}\mathcal{L}_{\text{aux}}^{(r)}\right],$$
   $$\alpha(e) = \begin{cases} 0.4, & 1 \le e \le 100 \\ 0.4 \times 0.8^{1 + \lfloor (e - 101)/5 \rfloor}, & e > 100. \end{cases}$$

### 3.3. Các Hàm Loss Ablation (`A2` — Kiểm chứng riêng ở Giai đoạn 4)
Bổ sung thêm hai nhánh vào `build_criterion()` trong `src/losses/pit_sisnr.py`:
1. **`mr_stft_3res_fixed`:** Tổ hợp 3 độ phân giải `[(256, 64, w=0.25), (512, 128, w=0.50), (1024, 256, w=0.25)]` như code gốc `PromptFormer/losses.py`, **nhưng vá lỗi bằng cách thêm `torch.clamp(scale, min=1.0e-2)`** vào cả 3 độ phân giải và tính PIT theo từng tầng.
2. **`scale_aware_per_stage`:** Hiện thực đúng mô tả lý thuyết trong bản thảo paper `PromptFormer`:
   * Độ phân giải gắn với 4 tầng decoder (thô $\rightarrow$ tinh): `[(2048, 512), (1024, 256), (512, 128), (256, 64)]`.
   * Tái sử dụng hoán vị tối ưu $\pi^*$ tìm được từ $\mathcal{L}_{\text{main}}$ (không chạy PIT riêng cho aux stages).
   * Trên từng cặp đã gán $\pi^*(j)$ tại stage $r$, chuẩn hoá RMS hoặc scale-invariant với `clamp(min=1e-2)` rồi tính kết hợp Spectral Convergence + Log-Magnitude L1:
     $$\ell_{\text{SC+Log}}^{(r)} = \frac{\Vert M_{\text{est}} - M_{\text{tgt}}\Vert_F}{\Vert M_{\text{tgt}}\Vert_F + \epsilon} + \big\Vert \log(M_{\text{est}} + \epsilon) - \log(M_{\text{tgt}} + \epsilon) \big\Vert_1.$$

---

## 4. ĐẶC TẢ KIẾN TRÚC MỞ RỘNG (`A0` $\rightarrow$ `A1` $\rightarrow$ `B1 / B2 / B3`)

### 4.1. Nguyên tắc Cắm Module (Modular Hooks) trên `sepre_project/`
Dựa trên kiến trúc hiện tại của `sepre_project/src/models/sepreformer.py`, cần thực hiện **3 chỉnh sửa có tính tương thích ngược 100% với `A0`** khi triển khai mã nguồn:

1. **Tách riêng Factory Upsampler cho EGA vs Decoder (`ega_upsampler` & `dec_upsampler`):**
   * Trong `sepre_project` hiện tại, `NearestUpsampler` không chứa trọng số học nên truyền chung 1 instance vào tất cả 22 khối `EGA` (`4×2` encoder + `1×2` bottleneck + `4×3` decoder).
   * **QUY TẮC BẮT BUỘC KHI DÙNG `DySample1D`:** Mỗi khối `EGA` phải gọi `build_upsampler(ega_upsampler_cfg)` **bên trong constructor của `EGA`** để sở hữu **1 instance `DySample1DUpsampler` độc lập** (`22` instances $\times 516 = 11,352$ tham số). Tuyệt đối không dùng chung 1 `Conv1d(128, 4, 1)` giữa các tỷ lệ thời gian $T, T/2, T/4, T/8, T/16$.
   * Với Decoder $\times 2$ (`Separator.forward`), khởi tạo `self.dec_upsamplers = nn.ModuleList([build_upsampler(dec_upsampler_cfg) for _ in range(num_stages)])` (`NearestUpsampler` cho `A0/A1/B1/B2`; `4` instance `DySample1DUpsampler` độc lập $\times 516 = 2,064$ tham số cho `B3`).
2. **Bảo toàn 1 Splitter dùng chung duy nhất (`self.splitter`):** Giữ nguyên cơ chế 1 module `self.splitter` cho 4 nhánh skip + 1 bottleneck trong `Separator`, không tạo bản sao dư gây phình `+263,680` tham số.
3. **Khớp độ dài đầu ra `main`:** Trong `SepReformer.forward`, cắt `audio = [self.audio_decoder(out_layer_output[spk])[..., :target_seq_len] for spk in range(self.num_spks)]` để an toàn với mọi chiều dài câu kiểm thử `tt` bất kỳ (giống nhánh `audio_aux`).

### 4.2. Đặc tả Toán học & Luồng Tensor của 4 Module Mới

#### A. `PromptSpeakerSplit_v1` (Dùng cho cấu hình tái lập `A1_promptformer_v1`)
Giữ nguyên toán học của `PromptSpeakerSplit` trong `references/PromptFormer/promptformer/modules.py:410-481` để kiểm chứng chính xác giả thuyết "chỉ cần sửa data `min_segment` và LR là `PromptFormer v1` đã hồi phục điểm số":
* Siêu tham số: `in_channels = 128`, `num_spks = 2`, `num_tokens = 16`, `hidden_scale = 4`, `init_std = 0.02`, `refine_kernel_size = 3`.
* Đầu vào $H \in \mathbb{R}^{B \times F \times T_r}$.
* Chuẩn hoá $X = \text{LN}(H^\top) \in \mathbb{R}^{B \times T_r \times F}$, prompt $P = \text{LN}(P_{\text{base}}) + P_{\text{pos}} \in \mathbb{R}^{B \times J \times N_p \times F}$.
* Cross-Attention `query = Q(P)` $[B, J, N_p, F]$, `key = K(X)`, `value = V(X)`:
  $$A = \operatorname{softmax}_{\text{dim}=T_r}\left(\frac{Q(P) K(X)^\top}{\sqrt{F}}\right) \in \mathbb{R}^{B \times J \times N_p \times T_r}.$$
* Tóm tắt toàn câu: $S = \operatorname{mean}_{N_p}(A \cdot V(X)) + \operatorname{mean}_{N_p}(P) \in \mathbb{R}^{B \times J \times F}$, $[\gamma, \beta] = \text{MLP}_{F \to 4F \to 2F}(S)$.
* Điều biến & tinh chỉnh cục bộ:
  $$g(t) = 1 + \operatorname{mean}_{N_p}(A)_{:, :, :, t}, \quad \tilde{H} = H_{[:, \text{None}]} \odot (1 + \gamma_{[:, :, :, \text{None}]}) \odot g(t) + \beta_{[:, :, :, \text{None}]},$$
  $$\text{Out} = \text{GN}_{1}(\tilde{H}_{\text{flat}} + \text{RefineDWConv}_{k=3}(\tilde{H}_{\text{flat}})) \in \mathbb{R}^{(B \cdot J) \times F \times T_r}.$$
* **Tổng tham số:** Đúng **`271,104`** tham số (`+7,424` so với `FixedConvSplit`).

#### B. `FrameWisePromptFiLM_v2` (Đóng góp chính — Dùng cho `B1_promptfilm_v2` & `B3`)
Khắc phục triệt để 3 điểm yếu chí tử của `v1`: (i) `time_gate` suy biến về $1 + 1/T_r$, (ii) $\gamma, \beta$ bất biến theo thời gian không tách nổi điểm chuyển giọng/chồng lấn theo khung, và (iii) thiếu tương tác cạnh tranh giữa hai khe người nói (speaker slot competition) trước khi tạo mask/FiLM.

Cho đặc trưng đầu vào $H \in \mathbb{R}^{B \times F \times T_r}$ ($F = 128$, $J = 2$, $N_p = 16$, $H_{\text{attn}} = 8$ heads, $d_h = 16$):

1. **Chuẩn bị chuỗi & Prompt cơ sở:**
   $$X = \text{LN}_{\text{lat}}(H^\top) \in \mathbb{R}^{B \times T_r \times F}, \qquad P^{(0)} = \text{LN}_{\text{prm}}(P_{\text{base}}) + P_{\text{pos}} \in \mathbb{R}^{B \times J \times N_p \times F}.$$
2. **Bước 1 — Trích xuất Prompt thích ứng theo câu (`MHCA_p<-f`):**
   Mỗi nhóm prompt $P_j^{(0)}$ làm **Query** truy vấn đặc trưng toàn câu $X$ (Key/Value) để "bắt" chất giọng đặc trưng của một người nói trong chính hỗn hợp đầu vào:
   $$U^{(1)}_j = P_j^{(0)} + \text{MHA}_{\text{ext}}\big(Q=P_j^{(0)},\; K=X,\; V=X\big) \in \mathbb{R}^{B \times N_p \times F}.$$
3. **Bước 2 — Cạnh tranh Liên-Người-Nói trên Không gian Prompt (`MHSA_compete`):**
   Ghép toàn bộ $J \cdot N_p = 32$ token thành $[U^{(1)}_1; U^{(1)}_2] \in \mathbb{R}^{B \times (J N_p) \times F}$ và chạy 1 lớp Self-Attention (chi phí cực nhỏ vì $32 \times 32$):
   $$U = U^{(1)} + \text{MHA}_{\text{cmp}}\big(\text{LN}_{\text{cmp}}(U^{(1)})\big) \quad \longrightarrow \quad \text{tách lại } U_j \in \mathbb{R}^{B \times N_p \times F}.$$
   *(Vai trò: ép hai bộ prompt $U_1, U_2$ phân cực về hai nguồn nói khác nhau thay vì cùng bám vào giọng nói to hơn.)*
4. **Bước 3 — Đọc bộ nhớ Prompt theo Từng Khung Thời Gian (`MHCA_f<-p`):**
   Đảo vai trò Attention: **mỗi khung thời gian $t$ trong $X$ làm Query** đọc bộ nhớ prompt $U_j$ ($N_p = 16$ tokens). Phép `softmax` lúc này chuẩn hoá theo chiều $N_p = 16$ (hữu hạn, hằng số) nên **trọng số không bị pha loãng khi $T_r$ tăng**:
   $$R_j = \text{MHA}_{\text{rd}}\big(Q=\text{LN}_{q}(X),\; K=\text{LN}_{kv}(U_j),\; V=\text{LN}_{kv}(U_j)\big) \in \mathbb{R}^{B \times T_r \times F}.$$
   Tạo đặc trưng điều kiện tổng hợp từng frame bằng cách cộng neo toàn cục của speaker $\bar{U}_j = \frac{1}{N_p}\sum_{n=1}^{N_p} U_{j,n} \in \mathbb{R}^{B \times 1 \times F}$:
   $$[\gamma_j(t),\; \beta_j(t)] = \text{MLP}_{F \to 4F \to 2F}\big(R_j(t) + \bar{U}_j\big) \in \mathbb{R}^{B \times T_r \times 2F}.$$
5. **Bước 4 — Điều biến FiLM có giới hạn (Bounded FiLM) & Tinh chỉnh cục bộ:**
   Loại bỏ hoàn toàn `time_gate`; sử dụng hàm chặn $\tanh(\cdot)$ kết hợp tham số khuếch đại học được $\eta_\gamma, \eta_\beta \in \mathbb{R}^{1 \times 1 \times F \times 1}$ khởi tạo bằng `0.1`:
   $$\tilde{H}_j(:, t) = H(:, t) \odot \Big(1 + \eta_\gamma \odot \tanh\big(\gamma_j(t)\big)\Big) + \eta_\beta \odot \beta_j(t),$$
   $$\text{Out} = \text{GN}_1\big(\tilde{H}_{\text{flat}} + \text{RefineDWConv}_{k=3}(\tilde{H}_{\text{flat}})\big) \in \mathbb{R}^{(B \cdot J) \times F \times T_r}.$$
   * **Tính chất khởi tạo:** Tại step 0, hệ số scale nằm gọn trong khoảng $[0.9, 1.1]$ (rất gần identity giúp 50 epoch đầu hội tụ ổn định như `A0`), đồng thời $\tilde{H}_1 \ne \tilde{H}_2$ ngay lập tức nhờ $P^{(0)}_1 \ne P^{(0)}_2$ (phá đối xứng hoàn hảo).
   * **Chi tiết tối ưu tốc độ trên RTX 5090:** Toàn bộ phép attention trong Steps 1–3 sử dụng `F.scaled_dot_product_attention(q, k, v)` (Flash/Efficient Attention phần cứng Blackwell).
   * **Tổng tham số:** Đúng **`420,736`** tham số (`+157,056` so với `FixedConvSplit`).

#### C. `StaticPromptFiLM_v2` (Ablation cùng số tham số cho `B2_promptfilm_v2_static`)
Sử dụng **chính xác 100% các lớp và trọng số của `FrameWisePromptFiLM_v2`** (`420,736` tham số, `Params(B2) == Params(B1)` từng bit), duy nhất ở Bước 3 thay Query $X \in \mathbb{R}^{B \times T_r \times F}$ bằng vectơ trung bình theo thời gian:
$$X_{\text{static}} = \frac{1}{T_r}\sum_{t=1}^{T_r} X(:, t, :) \in \mathbb{R}^{B \times 1 \times F},$$
từ đó sinh $\gamma_j, \beta_j \in \mathbb{R}^{B \times 1 \times F}$ rồi broadcast cho mọi $t \in [1, T_r]$.  
$\rightarrow$ Nếu `B1 > B2` có ý nghĩa thống kê trên `WSJ0-2mix`, dự án có **bằng chứng nhân quả sạch 100%** rằng cải tiến đến từ **điều biến theo từng frame**, không phải do tăng thêm $+157\text{k}$ tham số.

#### D. `DySample1DUpsampler` (Cắm cho `EGA` ở `A1`, và cả `EGA + Decoder` ở `B3`)
Chuyển thể nguyên vẹn công thức của `references/PromptFormer/promptformer/modules.py:53-112` vào `src/models/upsamplers.py`:
* Siêu tham số: `channels = 128`, `groups = 4`, `scope_factor = 0.25`, `align_corners = False`, `padding_mode = "border"`.
* Khởi tạo: `self.offset_proj = nn.Conv1d(128, 4, kernel_size=1, bias=True)` được **khởi tạo toàn bộ trọng số và bias bằng `0.0`** (`zeros_`). Ở step 0, `offsets == 0` khiến `DySample1D` trùng khớp hoàn toàn với nội suy tuyến tính chuẩn, bảo đảm ổn định khi khởi đầu.
* Khi suy luận tới `target_len`:
  $$\Delta p = 0.25 \cdot \text{Upsample}_{\text{linear}}\big(\text{Conv1d}(x),\, T_{\text{target}}\big), \quad p_0(t) = \frac{(t + 0.5) T_{\text{in}}}{T_{\text{target}}} - 0.5,$$
  $$\text{grid}_x = \frac{2\big(p_0(t) + \Delta p + 0.5\big)}{T_{\text{in}}} - 1 \;\longrightarrow\; \text{F.grid\_sample}(\text{grouped}(x), [\text{grid}_x, 0], \text{bilinear}, \text{border}).$$
* **Tổng tham số:** **`516`** tham số / instance (`22 × 516 = 11,352` trong EGA; thêm `4 × 516 = 2,064` cho Decoder ở `B3`).

### 4.3. Bảng Kiểm toán Tham số & Độ phức tạp (Đo bằng `src/utils/profiler.py` & `FlopCounterMode`)

| Cấu hình | Splitter | EGA Upsampler | Dec Upsampler | Aux Loss | Params (Inference) | Params (+Aux Heads) | MACs Inference (1s @ 8kHz) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`A0_sepreformer_b`** | `FixedConvSplit` | `Nearest` | `Nearest` | `512/128` | **`14,147,840`** | **`14,691,584`** | **`20.00 G/s`** |
| **`A1_promptformer_v1`** | `PromptSpeakerSplit_v1` | `DySample1D (×22)` | `Nearest` | `512/128` | **`14,166,616`** (`+18.8k`) | **`14,710,360`** | **`19.28 G/s`** *(~19.3)* |
| **`B1_promptfilm_v2`** | `FrameWisePromptFiLM_v2` | `Nearest` | `Nearest` | `512/128` | **`14,304,896`** (`+157.1k`) | **`14,848,640`** | **`21.16 G/s`** |
| **`B2_promptfilm_v2_static`** | `StaticPromptFiLM_v2` | `Nearest` | `Nearest` | `512/128` | **`14,304,896`** (`== B1`) | **`14,848,640`** | **`19.39 G/s`** |
| **`B3_promptfilm_v2_dysample`** | `FrameWisePromptFiLM_v2` | `DySample1D (×22)` | `DySample1D (×4)` | `512/128` | **`14,318,312`** (`+170.5k`) | **`14,862,056`** | **`~21.2 G/s`** *(ghi chú\*)* |

> \* *Ghi chú kỹ thuật về profiler:* `torch.utils.flop_counter.FlopCounterMode` đo chuẩn `20.00 G/s` cho `A0`, `19.28 G/s` cho `A1`, `21.16 G/s` cho `B1`, nhưng không tự đếm FLOPs nội suy song tuyến bên trong nhân C++ của `F.grid_sample`. Do đó, khi báo cáo bảng trong bài báo của `B3` cần cộng thêm chi phí lý thuyết rất nhỏ của `grid_sample` ($\approx +0.02\text{ G MACs/s}$).

---

## 5. HẠ TẦNG VẬN HÀNH & ĐIỀU PHỐI SONG SONG TRÊN `2× RTX 5090`

### 5.1. Yêu cầu Phần mềm cho Kiến trúc Blackwell (`sm_120`, 32 GB VRAM)
Môi trường trên máy chủ Linux Ubuntu 22.04/24.04 LTS (và tương thích Windows):
* **Driver NVIDIA:** $\ge 570.xx$ hỗ trợ CUDA 12.8+.
* **Python:** `3.11.x` (tạo virtualenv sạch tại `sepre_project/.venv`).
* **PyTorch Stack (Bắt buộc):** **`torch >= 2.7.0` biên dịch `cu128`** (`pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio`). Tuyệt đối không cài `torch==2.1.2` từ `SepReformer/requirements.txt` vì không hỗ trợ `sm_120`.
* **Thư viện lõi:** `soundfile`, `scipy`, `numpy`, `pyyaml`, `tqdm`, `tensorboard`, `mir_eval`, `ptflops`, `pytest`, `git-lfs`.

### 5.2. Cấu hình Runtime Tối ưu Cho 32 GB VRAM trên Mỗi Card RTX 5090
Dựa trên thực nghiệm đo VRAM thực tế của `sepre_project`:
* Khi `batch_size = 2, T = 32,000 (4s)`, đỉnh bộ nhớ ở chế độ tắt checkpointing là **`11.635 GB`** (nên ở RTX 5050 8 GB phải bật `gradient_checkpointing: true` để hạ xuống `4.732 GB`).
* Trên **`RTX 5090 (32 GB VRAM)`**, `11.64 GB` chỉ chiếm **$36.4\%$** dung lượng VRAM của mỗi card. Do đó:
  1. **Tắt hoàn toàn Gradient Checkpointing (`runtime.gradient_checkpointing: false`):** Tránh phải chạy lại toàn bộ các khối Encoder/Decoder khi backward, tăng tốc độ huấn luyện thêm **~25–30%** mà hoàn toàn không có nguy cơ OOM.
  2. **Bật đồng nhất TF32 (`runtime.tf32: true`):** Cả `A0` lẫn mọi cấu hình `PromptFormer` đều phải bật `allow_tf32 = True` như nhau để bảo toàn công bằng tuyệt đối và tận dụng Tensor Core Blackwell.
  3. **Cấp phát bộ nhớ động theo hệ điều hành:**
     * **Linux Ubuntu (mặc định Spec này):** `runtime.cuda_alloc_conf: "expandable_segments:True"`.
     * **Windows Server/Workstation (nếu chạy trên Windows):** `runtime.cuda_alloc_conf: "max_split_size_mb:128"`.
  4. **DataLoader tốc độ cao:** `num_workers: 8`, `pin_memory: true`, `persistent_workers: true` cho mỗi GPU worker (tổng 16 worker trên máy chủ nhiều nhân CPU).
  5. **Độ chính xác FP32 cho `BatchNorm1d` & Loss:** Không bật `torch.amp.autocast(bf16/fp16)` đại trà ở giai đoạn tái lập chuẩn nhằm giữ sai số số học tương đương `< 1e-5` với công thức gốc; tốc độ với `TF32 + no gradient checkpointing` trên `RTX 5090` đã rất nhanh.

### 5.3. Mô hình Điều phối Song song 2 GPU Không Chia Batch (`scripts/run_2gpu_queue.py`)

```mermaid
flowchart TB
    Q["Danh sach Job theo Gate (YAML Config + Seed)"] --> D{"Phan phoi 2 Worker doc lap"}
    D -->|"CUDA_VISIBLE_DEVICES=0 | bs=2"| W0["Worker GPU 0 (RTX 5090 #0 - 32GB)<br/>Vi du: A0 seed=42 -> B1 seed=42 -> B3 seed=42"]
    D -->|"CUDA_VISIBLE_DEVICES=1 | bs=2"| W1["Worker GPU 1 (RTX 5090 #1 - 32GB)<br/>Vi du: A0 seed=123 -> A1 seed=42 -> B2 seed=42"]
    W0 -->|"Atomic save last.pth + Auto-resume"| G{"Kiem tra Cong (Gate Check)<br/>Epoch 100 / Epoch 200"}
    W1 -->|"Atomic save last.pth + Auto-resume"| G
    G -->|"Dat nguong"| N["Mo khoa Giai doan tiep theo + Paired t-test"]
    G -->|"Khong dat"| S["Dung Pipeline de chan doan"]
```

**Thiết kế bắt buộc của `scripts/run_2gpu_queue.py` (hỗ trợ Linux + Windows):**
* Chạy 2 subprocess song song, mỗi subprocess nhận biến môi trường `CUDA_VISIBLE_DEVICES="0"` hoặc `CUDA_VISIBLE_DEVICES="1"` (tức bên trong mỗi tiến trình Python, `device` luôn là `cuda:0` và `batch_size = 2`).
* **Không dùng `DataParallel` hay `DDP`** vì tổng batch của recipe là `2` — mọi cách chia batch ra 2 GPU đều làm `batch_size_per_gpu = 1`, làm lệch kỳ vọng/phương sai của 30 lớp `BatchNorm1d`.
* Trước khi khởi chạy job mới, script kiểm tra nếu đã tồn tại `<output_dir>/checkpoints/last.pth` thì tự động truyền `--resume` (nếu chưa xong `max_epochs`) để phục hồi không mất công sức khi mất điện hoặc khởi động lại server.
* Ghi log tách biệt vào `<output_dir>/worker_stdout.log` để theo dõi đồng thời trong `tmux` trên Ubuntu Linux:
  ```bash
  # Ví dụ chạy trong phiên tmux trên server Linux Ubuntu 2x RTX 5090:
  tmux new -s promptformer_exp
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/run_2gpu_queue.py --stage gate1 --gpu0 configs/wsj0_a0_s42.yaml --gpu1 configs/wsj0_a0_s123.yaml
  ```

### 5.4. Bộ Cấu hình Mẫu cho `2× RTX 5090` (`configs/wsj0_*_5090.yaml`)
Mọi cấu hình kế thừa khung `a0_sepreformer_b.yaml` với các điều chỉnh chuẩn cho server `2× RTX 5090` Linux và chỉ thay đổi các trường tương ứng từng biến thể:

```yaml
# Khung chuẩn cho server Linux 2x RTX 5090 (ví dụ: configs/wsj0_b1_promptfilm_v2_s42.yaml)
experiment:
  name: "wsj0_b1_promptfilm_v2_s42"
  seed: 42
  output_dir: "runs/wsj0_b1_promptfilm_v2_s42"

runtime:
  device: "cuda"
  tf32: true
  cudnn_benchmark: false
  cuda_alloc_conf: "expandable_segments:True"   # Đổi thành "max_split_size_mb:128" nếu chạy trên Windows
  gradient_checkpointing: false                 # Tắt để chạy tốc độ tối đa trên 32 GB VRAM

dataset:
  sampling_rate: 8000
  max_len: 32000
  manifests_dir: "manifests/wsj0_2mix"          # tr=26,038 | cv=6,546 | tt=3,000
  valid_deterministic_crop: false               # Phải giống hệt giữa A0 và toàn bộ PromptFormer

dataloader:
  batch_size: 2                                 # Quy tắc cứng bảo vệ BatchNorm1d
  num_workers: 8
  pin_memory: true
  persistent_workers: true
  drop_last: false

model:
  separator:
    splitter:
      # A0: "fixed_conv"
      # A1: "prompt_v1"
      # B1/B3: "prompt_film_v2" (static_query: false)
      # B2: "prompt_film_v2" (static_query: true)
      type: "prompt_film_v2"
      in_channels: 128
      num_spks: 2
      num_tokens: 16
      num_heads: 8
      hidden_scale: 4
      init_std: 0.02
      refine_kernel_size: 3
      film_scale_init: 0.1
      static_query: false
    ega_upsampler:
      # A0/B1/B2: "nearest" | A1/B3: "dysample1d"
      type: "nearest"
      channels: 128
      groups: 4
      scope_factor: 0.25
      align_corners: false
      padding_mode: "border"
    dec_upsampler:
      # A0/A1/B1/B2: "nearest" | B3: "dysample1d"
      type: "nearest"

criterion:
  # Khoá cứng "sepreformer_multistage" cho A0, A1, B1, B2, B3
  type: "sepreformer_multistage"
  # ... giữ nguyên 512/128 Hann, clamp(scale, min=1e-2), alpha=0.4 giảm sau Epoch 100

scheduler:
  warmup_steps: 1000
  start_scheduling_epoch: 50
  plateau: { mode: "min", factor: 0.8, patience: 2, min_lr: 1.0e-10 }

trainer:
  max_epochs: 200
  grad_clip_norm: 5.0
  keep_last_n: 5
  milestone_epochs: [100, 180]
```

---

## 6. LỊCH THỰC NGHIỆM PHÂN TẦNG (GATES 0 $\rightarrow$ 5) & GIAO THỨC THỐNG KÊ

Mỗi giai đoạn có **cổng kiểm tra định lượng rõ ràng**. Không chạy giai đoạn sau nếu giai đoạn trước chưa vượt cổng:

| Giai đoạn | GPU 0 (`CUDA_VISIBLE_DEVICES=0`) | GPU 1 (`CUDA_VISIBLE_DEVICES=1`) | Điều kiện Qua Cổng (Go / No-Go Gate) |
| :--- | :--- | :--- | :--- |
| **Gate 0: Chuẩn bị** *(0 GPU-giờ train)* | Chạy `segment_prep.py` tạo `wsj0_2mix_min_segment` + đối chiếu 9 file `.scp` gốc. | Chạy `pytest`, `profiler.py`, và **test zero-shot `epoch.0180.pth`** trên `3,000` câu `tt`. | **1.** Đúng `26,038 / 6,546 / 3,000` khóa `.scp`.<br>**2.** `epoch.0180.pth` đạt $\approx 23.8\text{ dB}$ trên `tt` (nếu thấp, kiểm tra ngay file WAV `tt`!). |
| **Gate 1: Baseline `A0`** | `A0_sepreformer_b` — `seed = 42` (`200` epochs) | `A0_sepreformer_b` — `seed = 123` (`200` epochs) | $\overline{\text{SI-SNRi}}(A_0) \ge \mathbf{23.60\text{ dB}}$ (trung bình 2 seed). Nếu `< 23.60 dB`, **dừng lại kiểm tra data/LR**. |
| **Gate 2: Kiểm chứng `A1` & Đóng góp `B1`** | `B1_promptfilm_v2` — `seed = 42` (`200` epochs) | `A1_promptformer_v1` — `seed = 42` (`200` epochs) | **Early Gate tại Epoch 100 (`epoch_0100.pth`):** Nếu `B1` hoặc `A1` hơn `A0 (seed=42)` ở Ep.100 từ $\ge +0.10\text{ dB}$ $\rightarrow$ ưu tiên chạy tiếp & mở Gate 3. |
| **Gate 3: Ablation & Seed 2** | `B3_promptfilm_v2_dysample` — `seed = 42` | `B2_promptfilm_v2_static` — `seed = 42` | Chạy xong 200 epochs, kiểm tra `B1 > B2` (chứng minh Frame-wise vượt Static cùng tham số), chọn cấu hình tốt nhất (`B* = argmax(B1, B3)`) chạy tiếp **`seed = 123`** (và `seed = 2026` nếu chênh lệch sát $+0.10\text{ dB}$). |
| **Gate 4: Loss Ablation & Seed 2 hoàn thiện** | `B*` — `seed = 123` (hoặc `A2_mrstft_fixed` nếu `B*` đã có `seed=123`) | `A2_scale_aware_per_stage` — `seed = 42` | **Mọi cấu hình báo cáo chính đều có $\ge 2$ seeds (`42`, `123`)**. Chạy `scripts/statistical_report.py` xác nhận $\Delta\overline{\text{SI-SNRi}} \ge +0.10\text{ dB}$, $p < 0.05$. |
| **Gate 5: Tổng quát hoá** *(Tuỳ chọn sau khi đạt WSJ0-2mix)* | `Libri2Mix (39,077/4,062/3,000)`: `A0` (`seed=42`) | `Libri2Mix`: `B*` (`seed=42`) | Chỉ đổi `manifests_dir: "manifests/libri2mix"` để chứng minh không bị overfit trên `WSJ0-2mix`. |

### 6.1. Giao thức Xử lý Nếu Tại Epoch 100 (`Gate 2`) Chưa Vượt `+0.10 dB`
1. **Trường hợp 1 (`A1` hồi phục gần `A0` $\approx 23.6\text{ dB}$ nhưng chưa vượt, `B1` chưa tách rõ 2 giọng):**
   * Kiểm tra log giá trị $\|\gamma_j(t)\|_2$, độ lệch cosine $\cos(\tilde{H}_1, \tilde{H}_2)$ và gradient norm qua `PromptFiLM`. Nếu `B1` vẫn quá gần `identity`, kiểm tra tỷ lệ học trên `gamma_scale, beta_scale` (có thể tăng `film_scale_init` lên `0.2` hoặc kiểm tra hiệu ứng bước *Inter-Speaker Prompt Competition*).
2. **Trường hợp 2 (`B1` thắng `A0` tại Epoch 100 khoảng `+0.05` đến `+0.09 dB`, nhưng mất ổn định cuối epoch 150–200):**
   * Kiểm tra xem `ReduceLROnPlateau` ở Epoch 51–100 có bị nhiễu validation random crop kích hoạt sớm hơn `A0` không; bật `valid_deterministic_crop: true` đồng nhất cho cả `A0` và `B1` để ổn định lịch giảm LR.
3. **Trường hợp 3 (Cả `B1` lẫn `B3` đều vượt `A0` ở `best_valid` / `epoch_0200` từ `+0.10 dB` trở lên):**
   * Hoàn thành ngay `seed = 123` và `seed = 2026` cho `A0` và `B*`, tổng hợp bảng thống kê.

### 6.2. Giao thức Kiểm định Thống kê (`scripts/statistical_report.py`)
Do `src/engine/evaluator.py` đã xuất file `per_utterance_metrics.csv` chứa cột `[utt_id, sisnri, sdri, spk0_sisnri, spk1_sisnri]` cho đầy đủ `3,000` câu `tt`:
* **Kiểm định bắt cặp theo câu (Utterance-level Paired t-test & Wilcoxon):**
  Tính hiệu từng câu $d_i = \text{SI-SNRi}_{B^*, i} - \text{SI-SNRi}_{A_0, i}$ với $i = 1 \dots 3000$ (so sánh cùng seed hoặc trung bình theo seed cho từng câu `utt_id` đã căn chỉnh), chạy `scipy.stats.ttest_rel(scores_B, scores_A0)` và tính **95% Bootstrap Confidence Interval** (10,000 mẫu bootstrap có hoàn lại).
* **Quy tắc tính trung bình cuối `avg_last5`:**
  Dùng `src/utils/checkpoint.py::average_checkpoints` trên `epoch_0196.pth .. epoch_0200.pth`, lưu thành `avg_last5.pth` và **báo cáo ở một dòng riêng biệt** so với kết quả của `best_valid.pth` và `epoch_0200.pth` / `epoch_0180.pth` (tuyệt đối không lấy `avg_last5` của `PromptFormer` đi so với single-checkpoint của `SepReformer`).

---

## 7. BẢN ĐỒ TRIỂN KHAI MÃ NGUỒN TRONG `sepre_project/` & HỢP ĐỒNG KIỂM THỬ (`PYTEST`)

> **Lưu ý:** Tài liệu này chỉ đặc tả kỹ thuật. Khi team tiến hành bước code tiếp theo trên `sepre_project/`, toàn bộ thay đổi được tổ chức theo bản đồ dưới đây để **không làm gãy bất kỳ bài kiểm thử parity nào của Baseline `A0`**.

### 7.1. Bản đồ File Tác động trong `sepre_project/`

| Tệp tin trong `sepre_project/` | Trạng thái | Thay đổi Chi tiết Cần Thực hiện |
| :--- | :--- | :--- |
| `src/data/segment_prep.py` | **Giữ nguyên** | Đã khớp 100% MATLAB `mix_segments_wsjmix_8k.m` và `.scp` chính thức. |
| `src/data/dataset.py` | **Mở rộng nhẹ** | Giữ nguyên mặc định; thêm tuỳ chọn `valid_deterministic_crop` (mặc định `false`) và bảo vệ `drop_last` nếu dataset tổng lẻ. |
| `src/models/upsamplers.py` | **Mở rộng** | Thêm `DySample1DUpsampler` đăng ký qua `build_upsampler({"type": "dysample1d", ...})`. |
| `src/models/splitters.py` | **Mở rộng** | Thêm `PromptSpeakerSplit_v1` (`type: "prompt_v1"`) và `FrameWisePromptFiLM_v2` (hỗ trợ `static_query: true/false`, `type: "prompt_film_v2"`). |
| `src/models/blocks.py` & `sepreformer.py` | **Mở rộng tương thích ngược** | Cho phép `EGA` tạo instance `upsampler` riêng khi `upsampler_cfg["type"] == "dysample1d"`, `Separator` tạo `dec_upsamplers` riêng từng stage, cắt `[..., :target_seq_len]` ở `audio` chính; **giữ nguyên behavior 100% với YAML `A0` cũ**. |
| `src/losses/pit_sisnr.py` | **Mở rộng** | Giữ `sepreformer_multistage` mặc định; thêm `mr_stft_3res_fixed` (có `clamp(1e-2)`) và `scale_aware_per_stage` (SC + Log-Mag dùng lại $\pi^*$) cho `A2`. |
| `src/utils/profiler.py` | **Cập nhật nhỏ** | Bổ sung ghi chú cảnh báo khi mô hình chứa `F.grid_sample` trong `FlopCounterMode`. |
| `src/engine/trainer.py` | **Giữ nguyên / Nhẹ** | Tắt `gradient_checkpointing` qua config YAML; đảm bảo `cuda_alloc_conf` hỗ trợ chuẩn `expandable_segments:True` trên Linux từ CLI/launcher trước khi `import torch`. |
| `scripts/run_2gpu_queue.py` | **Tạo mới** | Trình điều phối 2 worker `CUDA_VISIBLE_DEVICES=0/1`, auto-resume `last.pth`, tự chạy evaluate sau khi xong 200 epochs và check Gate. |
| `scripts/statistical_report.py` | **Tạo mới** | Đọc `per_utterance_metrics.csv` của các cặp hệ thống/seed, xuất bảng `mean ± std`, $\Delta\text{SI-SNRi}$, `paired t-test` ($p$-value) và 95% Bootstrap CI. |
| `configs/wsj0_*_5090.yaml` | **Tạo mới** | Bộ file YAML chuẩn hoá cho `A0`, `A1`, `B1`, `B2`, `B3`, `A2` trên `2× RTX 5090`. |

### 7.2. Hợp đồng Kiểm thử Tự động Bắt buộc (`tests/test_promptformer_modules.py`)
Trước khi bắt đầu chạy `Gate 0` trên máy `2× RTX 5090`, toàn bộ `pytest -v -s tests/` (bao gồm `9` test cũ của `A0` + **`8` test mới**) phải **PASS 100%**:
1. **Bảo toàn `A0`:** Tất cả `9` test hiện có (`test_parity_forward.py`, `test_parity_loss.py`, `test_segment_and_dataset.py`, `test_trainer_rtx5050.py`) tiếp tục PASS không sửa đổi điều kiện (`< 1e-5` với `epoch.0180.pth`).
2. **Đếm tham số chính xác từng cấu hình:** `A1 == 14,166,616`, `B1 == 14,304,896`, `B2 == 14,304,896` (`Params(B1) == Params(B2)`), `B3 == 14,318,312`.
3. **Không chia sẻ trọng số `DySample1D` nhầm:** Xác minh 22 `EGA.upsampler` (ở `A1/B3`) và 4 `dec_upsamplers` (ở `B3`) là các object tách biệt (`len({id(m) for m in upsamplers}) == 22` và `4`).
4. **Phá đối xứng tại Step 0 của `B1`:** Với đầu vào bất kỳ `[2, 128, 100]`, hai kênh tách ra $\tilde{H}_{spk0}$ và $\tilde{H}_{spk1}$ tại trạng thái vừa khởi tạo phải khác nhau đáng kể (`max_abs_diff > 1e-4`), không suy biến hai kênh giống hệt nhau.
5. **Chứng minh tính biến thiên thời gian của `B1` vs tính tĩnh của `B2`:** Với `B1`, giá trị chuẩn hoá dọc theo trục thời gian của $\gamma(t)$ có độ lệch chuẩn $\operatorname{std}_t(\gamma_j(t)) > 1e-4$; ngược lại với `B2`, hiệu giữa hai khung thời gian bất kỳ của $\gamma$ bằng chính xác `0.0`.
6. **Không suy biến $1/T_r$:** Khi tăng độ dài chuỗi đầu vào từ $T = 100$ lên $T = 2000$, phương sai chuẩn hoá theo trục thời gian của tín hiệu điều biến trên `B1` vẫn giữ ổn định cùng bậc độ lớn (không bị sụp giảm tỷ lệ nghịch theo $1/T$ như `time_gate` của `PromptSpeakerSplit_v1`).
7. **Thông suốt Gradient:** Chạy 1 bước `backward()` trên `B1` và `B3`; xác nhận **100% tham số** có `grad is not None` và không chứa `NaN`/`Inf` (đặc biệt là `offset_proj` khởi tạo bằng 0 của `DySample1D` vẫn nhận được gradient khác 0 từ tín hiệu đầu ra).
8. **Chốt chặn Guard:** `build_dataloaders` vẫn chặn mọi `batch_size != 2`; `compute_pit_sisnri` giữa bản `A0` và bản mở rộng cho ra số học đồng nhất.
