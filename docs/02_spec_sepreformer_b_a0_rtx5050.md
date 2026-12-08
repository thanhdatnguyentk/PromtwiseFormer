# ĐẶC TẢ KỸ THUẬT (SPECIFICATION): XÂY DỰNG WORKSPACE ĐỘC LẬP TÁI LẬP BASELINE SEPREFORMER-B (A0)

**Dự án:** Tái lập chuẩn SepReformer-B (`A0`) trên Codebase tự xây dựng và mở rộng cải tiến theo lộ trình (`Prompt-FiLM v2` / `CATU`)

**Mục tiêu cốt lõi:** Tự xây dựng từ đầu một codebase sạch, độc lập và chuẩn hóa để huấn luyện cấu hình Baseline `A0_sepreformer_b` đạt chuẩn công bố trên tập dữ liệu WSJ0-2mix: **$23.6 - 23.8\text{ dB}$ SI-SNRi** (không dùng Dynamic Mixing), khắc phục triệt để mức $23.26\text{ dB}$ của bản thảo cũ.

**Hạ tầng mục tiêu:** $1 \times$ **NVIDIA GeForce RTX 5050 (8 GB VRAM - Kiến trúc Blackwell)**. Chạy tuần tự từng tiến trình (Sequential Single-GPU Execution), bảo toàn tuyệt đối `batch_size = 2`.

> **Cập nhật bộ dữ liệu benchmark (Benchmark Dataset Update Note):** Do không có quyền truy cập bộ dữ liệu bản quyền `WSJ0-2mix`, benchmark thực thi chính được chuyển sang toàn bộ **Libri2Mix (`train-100` `min_segment`, `8 kHz`, `mix_clean`: `39,077` tr / `4,062` cv / `3,000` tt)** với cấu hình `configs/a0_libri2mix.yaml`. Mốc tham chiếu công bố trên Libri2Mix là **`21.7 dB` SI-SNRi** (SepReformer-B) so với `20.51 dB` (PromptFormer-B bản thảo trên bản chưa `min_segment`).

---

## 1. TRIẾT LÝ THIẾT KẾ: CLEAN-ROOM WORKSPACE & VAI TRÒ CÁC REPO THAM KHẢO

Thay vì chỉnh sửa chắp vá trực tiếp trên mã nguồn cũ, dự án áp dụng mô hình **Clean-Room Implementation**: tự tổ chức và viết lại toàn bộ codebase chính trong một thư mục mới độc lập, trong khi hai repo cũ được đóng băng ở chế độ **chỉ đọc (Read-only Reference)** để đối chiếu toán học và kiểm thử tương đương số học (numerical equivalence).

### 1.1. Phân tách rạch ròi vai trò các thư mục
1. **Workspace chính tự xây dựng (`src/` hoặc tên dự án riêng của bạn):**
   * **Độc lập 100% lúc vận hành:** Không `import` bất kỳ module nào từ `SepReformer` hay `PromptFormer` trong quá trình huấn luyện và suy luận (inference).
   * **Thiết kế hướng mở rộng (Modular Architecture):** Tách riêng các giao diện `Splitter` (để sau này cắm `FixedLinearSplit` cho `A0`, `PromptFiLM_v1` cho `A1`, `PromptFiLM_v2_FrameWise` cho `B1`, `PromptFiLM_v2_Static` cho `B2`), `Upsampler` (`NearestUpsample` cho `A0`, `CATU` cho `B3`) và `Criterion` (`SISNRMagLoss` cho `A0`, `ScaleAwareLoss` cho `A2`).
2. **Repo tham khảo 1 — `SepReformer` chính thức (`dmlguq456/SepReformer`, Read-only):**
   * Dùng để đọc chi tiết kiến trúc chuẩn tại `models/SepReformer_Base_WSJ0`.
   * Trích xuất bộ danh sách khóa phân đoạn gốc `.scp` của `wav8k/min_segment` (`26,038` mẫu train / `6,546` mẫu cv).
   * Lấy trọng số chính thức `epoch.0180.pth` để nạp thử vào code tự viết của bạn (qua script ánh xạ tên khóa `state_dict`), dùng làm bài kiểm tra vàng xác nhận code mô hình tự viết khớp tuyệt đối với code tác giả gốc (sai số đầu ra $< 10^{-6}$).
3. **Repo tham khảo 2 — `PromptFormer` bản thảo cũ (Read-only):**
   * Dùng như tài liệu đối chiếu "diff" để tránh lặp lại các bẫy thiết kế cũ (khối `SpkSplitStage` thừa `263,680` tham số, `time_gate` hằng số, lệch lịch giảm LR, lệch hàm Aux Loss) và tham khảo logic cơ sở của `Prompt-FiLM` / `CATU` khi sang Giai đoạn 2–3.

### 1.2. Các mốc tham chiếu khoa học từ cụm Paper liên quan
* **SepReformer (NeurIPS 2024 - `arXiv:2406.05983`):** Mốc chuẩn công bố trên WSJ0-2mix là **$23.8\text{ dB}$ SI-SNRi**.
* **FLASepformer (Interspeech 2025 - `arXiv:2508.19528`):** Mốc tái lập độc lập của SepReformer-B đạt **$23.6\text{ dB}$ SI-SNRi**. Đây là ngưỡng nghiệm thu cứng ($\ge 23.6\text{ dB}$) cho cấu hình `A0` trên codebase mới của bạn.
* **SepTDA (`arXiv:2401.12473`) & SR-CorrNet (`arXiv:2603.29097`):** Định hình nhánh tách kênh bằng *learned queries / attractor*. Ở bước tái lập `A0`, không đưa query/attractor vào mà giữ nguyên cơ chế tách tuyến tính/PConv nguyên bản.
* **vLLM / PagedAttention (`arXiv:2309.06180`):** Ngoài luồng độ chính xác tách tiếng, **bỏ qua hoàn toàn** trong giai đoạn này.

---

## 2. THIẾT LẬP MÔI TRƯỜNG & CẤU TRÚC WORKSPACE MỚI (PRE-FLIGHT SETUP)

### 2.1. Cấu trúc Thư mục Dự án Độc lập

Khởi tạo cây thư mục phân tách hoàn toàn giữa vùng tham khảo (`references/`), vùng dữ liệu (`data/`) và vùng mã nguồn chính do bạn làm chủ (`sepre_project/`):

```text
workspace_root/
├── references/                         # CHỈ ĐỌC (READ-ONLY) - Không chạm sửa, chỉ dùng đối chiếu & chạy pytest
│   ├── SepReformer/                    # git clone https://github.com/dmlguq456/SepReformer.git (+ git lfs pull)
│   └── PromptFormer/                   # Clone repo bản thảo để đọc đối chiếu các module cũ
│
├── data/                               # Dữ liệu âm thanh lưu trên ổ SSD/NVMe nội bộ
│   ├── wsj0_2mix_wav8k_min/            # Bản gốc 8kHz min (tr: 20,000 | cv: 5,000 | tt: 3,000)
│   └── wsj0_2mix_min_segment/          # Bản tiền xử lý theo chuẩn SepReformer (tr: 26,038 | cv: 6,546)
│
└── sepre_project/                      # WORKSPACE CHÍNH CỦA BẠN (Khởi tạo git repo riêng tại đây)
    ├── configs/
    │   └── a0_sepreformer_b.yaml       # Toàn bộ siêu tham số chuẩn hóa của Baseline A0
    ├── manifests/
    │   └── wsj0_2mix/                  # Chứa tr.scp (26,038), cv.scp (6,546), tt.scp (3,000) của riêng bạn
    ├── src/
    │   ├── data/
    │   │   ├── segment_prep.py         # Script cắt câu > 6s thành các đoạn 4s tạo tập min_segment
    │   │   └── dataset.py              # DataLoader chuẩn (xử lý câu <= 6s và tập test nguyên vẹn)
    │   ├── models/
    │   │   ├── encoder_decoder.py      # Audio Encoder (Conv1d) & Reconstruction Audio Decoder (ConvTranspose1d)
    │   │   ├── blocks.py               # Downsample, Global Block (EGA + GCFN), Local Block (CLA + GCFN), CS Block
    │   │   ├── splitters.py            # Module tách kênh (A0 dùng FixedSplit; chừa sẵn hook cho B1/B2 PromptFiLM)
    │   │   └── sepreformer.py          # Lắp ghép tổng thể kiến trúc ESSD (Early Split with Shared Decoder)
    │   ├── losses/
    │   │   └── pit_sisnr.py            # Clipped SI-SNR (tau=30dB), Utterance-PIT & Aux STFT-Mag SI-SNR (512/128)
    │   ├── engine/
    │   │   ├── trainer.py              # Vòng lặp train/valid, khóa LR 50 epoch đầu, quản lý alpha(e), chống tràn VRAM
    │   │   └── evaluator.py            # Đánh giá SI-SNRi / SDRi trên tt set + xuất kết quả từng utterance cho paired t-test
    │   └── utils/
    │       ├── weight_mapper.py        # Ánh xạ state_dict từ epoch.0180.pth gốc sang class SepReformer tự viết
    │       ├── profiler.py             # Đếm chính xác Params (inference vs train) & MACs/s cho 1 giây audio
    │       └── checkpoint.py           # Lưu/nạp resume an toàn và trung bình 5 checkpoints cuối
    ├── tests/
    │   ├── test_parity_forward.py      # Pytest đối chiếu output giữa model tự viết và model gốc (sai số ~ 0)
    │   └── test_parity_loss.py         # Pytest đối chiếu hàm loss tự viết và hàm loss gốc (khớp tới 1e-4 dB)
    ├── train.py                        # Điểm vào huấn luyện chính
    └── evaluate.py                     # Điểm vào đánh giá chính
```

### 2.2. Tải Tài nguyên Tham khảo & Kiểm tra Git LFS
1. Clone `https://github.com/dmlguq456/SepReformer.git` vào `references/SepReformer`.
2. **Bắt buộc kéo trọng số qua Git LFS:** Cài đặt `git-lfs` (`sudo apt install git-lfs && git lfs install`) và chạy `git lfs pull` trong `references/SepReformer` để tải đầy đủ file `epoch.0180.pth` (dung lượng thật khoảng ~55–60 MB, không phải file text pointer vài KB).
3. Giữ nguyên trạng thái sạch của cả hai thư mục trong `references/` (không sửa code bên trong đó; mọi logic mới đều viết hoàn toàn trong `sepre_project/`).

### 2.3. Chuẩn bị Dữ liệu & Hạ tầng Môi trường trên RTX 5050 (Blackwell)
* **Dữ liệu nền & Ổ cứng:** Chuẩn bị sẵn bộ `WSJ0-2mix` bản `wav8k/min` (`tr`: 20,000, `cv`: 5,000, `tt`: 3,000) trên ổ SSD/NVMe nội bộ còn trống tối thiểu **$60 - 80\text{ GB}$**.
* **Cài đặt PyTorch cho kiến trúc Blackwell (`sm_120`):**
  * RTX 5050 dùng kiến trúc Blackwell nên **tuyệt đối không cài** `torch==2.1.2` theo `requirements.txt` cũ.
  * Tạo môi trường ảo Python $3.10$ hoặc $3.11$ mới cho `sepre_project/` và cài đặt **PyTorch $\ge 2.7.0$ biên dịch với CUDA 12.8 (`cu128`)** cùng `torchaudio` tương ứng.
  * Cài đặt các gói cốt lõi cho codebase mới: `soundfile`, `scipy`, `pyyaml`, `tqdm`, `tensorboard`, `ptflops`, `pytest`.

---

## 3. CÁC QUY TẮC VÀNG KHI TỰ VIẾT LẠI CODE (TRÁNH 6 BẪY LỆCH KẾT QUẢ)

Khi tự hiện thực hóa codebase từ đầu, bạn sẽ chủ động loại bỏ được đồng thời cả **4 lỗi lệch công thức của PromptFormer cũ** lẫn **2 lỗi bug tiềm ẩn của repo SepReformer gốc**:

| STT | Hạng mục thiết kế | Lỗi ở các Repo cũ (Tham khảo để tránh) | Quy chuẩn bắt buộc trong Codebase mới (`sepre_project/`) |
| :--- | :--- | :--- | :--- |
| **1** | **Phân đoạn dữ liệu `min_segment`** | PromptFormer dùng 20,000 mẫu chuẩn cắt ngẫu nhiên 4s $\rightarrow$ mất $23\%$ số bước cập nhật mỗi epoch ($10,000$ vs $13,019$). | Viết `segment_prep.py` tạo đúng **`26,038` mẫu train** và **`6,546` mẫu cv** (câu $\le 6\text{ s}$ giữ nguyên, câu $> 6\text{ s}$ cắt thành các đoạn $4\text{ s}$). Khớp 100% khóa với `.scp` gốc. |
| **2** | **Lịch giảm LR (`start_scheduling`)** | PromptFormer gọi `ReduceLROnPlateau` ngay sau 1,000 bước warmup $\rightarrow$ LR tụt quá sớm. | Trong `trainer.py`: Warm-up tuyến tính ở Epoch 1, giữ cứng `lr = 1.0e-3` từ Epoch $2 \rightarrow 50$. **Chỉ gọi `scheduler.step(val_loss)` từ Epoch 51 trở đi.** |
| **3** | **Hàm Auxiliary Multi-loss** | PromptFormer dùng 3 độ phân giải STFT (256/512/1024) khác với baseline gốc. | Trong `pit_sisnr.py`: Tính **SI-SNR trên phổ biên độ STFT** với **1 độ phân giải duy nhất** (`n_fft=512`, `hop_length=128`) cho cả 4 tầng decoder phụ; trọng số $\alpha = 0.4$, giảm nhân $0.8$ mỗi 5 epoch sau Epoch 100. |
| **4** | **Số khối Speaker Split** | Cấu hình A0 cũ khai báo thừa 1 khối `SpkSplitStage` (`+263,680` tham số $\rightarrow$ `14.955M`). | Trong `sepreformer.py`: Chỉ khởi tạo đúng số tầng tách kênh cần thiết, kiểm toán khớp chính xác **`14,147,840`** tham số inference và **`14,691,584`** tham số kèm aux heads. |
| **5** | **Quản lý biến `best_valid_loss`** | Repo gốc `SepReformer` đặt nhầm khởi tạo `valid_loss_best` bên trong vòng lặp epoch, làm reset mốc tốt nhất mỗi epoch. | Trong `trainer.py`: Khởi tạo `best_valid_loss = float('inf')` **bên ngoài vòng lặp epoch** và lưu nó vào trong checkpoint để bảo toàn khi `--resume`. |
| **6** | **Logger độc lập không crash** | Repo gốc `SepReformer` gọi `self.wandb_run` không tồn tại gây crash ngay cuối Epoch 1. | Tự viết logger gọn nhẹ bằng `TensorBoard` + ghi file `metrics.jsonl` thuần túy sau mỗi epoch, không phụ thuộc tài khoản cloud bên ngoài. |

---

## 4. ĐẶC TẢ CHI TIẾT CÁC MODULE CẦN HIỆN THỰC TRONG `sepre_project/`

Để đảm bảo mô hình tự viết của bạn nạp vừa khít trọng số `epoch.0180.pth` của tác giả gốc (điều kiện tiên quyết để chứng minh code kiến trúc đúng 100%), hãy đối chiếu kỹ kích thước tensor, thứ tự lớp chuẩn hóa (`LayerNorm` / `BatchNorm1d`), `bias=True/False` và hàm kích hoạt theo `references/SepReformer/models/SepReformer_Base_WSJ0`:

### 4.1. Khối Mã hóa & Giải mã Âm thanh (`src/models/encoder_decoder.py`)
* **Audio Encoder:** `Conv1d(in_channels=1, out_channels=256, kernel_size=16, stride=4, padding=..., bias=...)` kèm hàm kích hoạt `GELU` (chiếu tín hiệu sóng âm về đặc trưng bước nhảy $4$ mẫu, chiều kênh $F_o = 256$, sau đó chiếu về chiều làm việc $F = 128$).
* **Audio Decoder (Main & Aux Heads):**
  * **Main Reconstructor:** Chiếu về $F_o = 256$ và dùng `ConvTranspose1d` (`kernel_size=16`, `stride=4`) tái tạo trực tiếp dạng sóng (*direct waveform mapping*, không nhân mask lên đầu ra encoder).
  * **4 Auxiliary Heads (chỉ bật khi `self.training == True` hoặc khi cần tính multi-loss):** Mỗi tầng giải mã trung gian $r \in \{1..4\}$ có nhánh chiếu riêng kết hợp `ConvTranspose1d` có stride tương ứng với tỷ lệ nén của tầng đó ($4 \times 2^r$) để đưa tín hiệu phụ về lại đúng độ dài thời gian của sóng âm gốc. Khi suy luận (`eval`/test), bỏ qua nhánh tính toán này để đạt đúng `20.0 G MACs/s`.

### 4.2. Mạng Phân tách Đa tỷ lệ ESSD (`src/models/blocks.py` & `sepreformer.py`)
Thiết kế gồm $R = 4$ tỷ lệ nén thời gian, chiều đặc trưng $F = 128$, số nguồn tách $J = 2$:
1. **Separation Encoder (Trước khi tách kênh):**
   * Gồm các tầng nối tiếp: `Downsampling` (`Depthwise Conv1d` kernel $5$, stride $2$ + `BatchNorm1d` + `GELU`) $\rightarrow$ các cặp khối **Local Block (CLA + GCFN)** và **Global Block (EGA + GCFN)**.
   * **EGA (Efficient Global Attention):** Đầu vào tách nhánh Gate tuyến tính và nhánh Attention; nén chiều thời gian bằng `AvgPool1d` xuống kích thước bottleneck cố định trước khi tính Multi-Head Self-Attention ($8$ heads, chú ý hiện thực đúng cơ chế Positional Encoding của bản gốc), sau đó phóng đại ngược về độ dài tầng hiện tại bằng `F.interpolate(..., mode='nearest')`, nhân với Gate và cộng kết nối tắt.
   * **CLA (Convolutional Local Attention):** Mở rộng kênh lên $2F = 256$ bằng Pointwise Conv, áp dụng `Depthwise Conv1d` với kernel lớn $K = 65$ kèm `BatchNorm1d` + `GELU` và cổng điều biến cục bộ.
   * **GCFN (Gated Convolutional Feed-Forward Network):** Mở rộng kênh lên $6F = 768$, qua `Depthwise Conv1d` (`kernel_size=3`) và cổng `GLU` thu về $3F = 384$, rồi chiếu ngược về $F = 128$.
2. **Module Speaker Split (`src/models/splitters.py`):**
   * Thiết kế theo dạng plugin class `BaseSpeakerSplitter`. Với `A0`, hiện thực `FixedConvSplit`: nhân bản/chiếu đặc trưng từ không gian chung $[B, F, T_r]$ sang không gian từng người nói $[B, J, F, T_r]$ tại nút thắt cổ chai (bottleneck) và tại $R = 4$ đường skip-connection truyền sang nhánh giải mã.
3. **Reconstruction Decoder (Dùng chung trọng số cho $J=2$ người nói):**
   * Tại mỗi tầng giải mã từ thô đến tinh: Phóng đại thời gian $\times 2$ bằng `Nearest Interpolation`, kết hợp đặc trưng từ nhánh skip-connection đã tách kênh, đi qua chuỗi **Global Block**, **Local Block** và **Cross-Speaker (CS) Transformer Block** (thực hiện MHSA dọc theo trục người nói $J$ tại từng mốc thời gian để triệt tiêu hiện tượng hai kênh phát trùng một giọng nói).

### 4.3. Bộ Chuyển đổi Trọng số & Kiểm thử Tương đương (`src/utils/weight_mapper.py`)
Vì bạn tự đặt tên biến/module sạch sẽ trong `sepre_project/`, tên khóa trong `model.state_dict()` của bạn sẽ khác tên khóa trong file `epoch.0180.pth` của tác giả gốc.
* Hãy viết một hàm ánh xạ tường minh `map_official_to_clean_state_dict(official_ckpt_path)` kiểm tra khớp 1-đối-1 toàn bộ các tensor trọng số (bao gồm cả `running_mean`, `running_var` của mọi lớp `BatchNorm1d`).
* Viết `tests/test_parity_forward.py`: Cho cùng một tensor âm thanh ngẫu nhiên chạy qua model trong `references/SepReformer` và model trong `sepre_project/` (cùng nạp `epoch.0180.pth` ở chế độ `.eval()`). Yêu cầu sai số tuyệt đối cực đại $\max |\hat{s}_{\text{clean}} - \hat{s}_{\text{ref}}| < 10^{-5}$. **Khi vượt qua bài test này, bạn hoàn toàn yên tâm 100% rằng codebase mới không có bất kỳ lỗi kiến trúc ngầm nào.**

### 4.4. Hàm Mất mát & Công thức Huấn luyện (`src/losses/pit_sisnr.py`)
* **Clipped SI-SNR ($\tau = 30\text{ dB}$):** Trừ trung bình (zero-mean) cả $s$ và $\hat{s}$ trước khi tính hình chiếu, kẹp ngưỡng trên tại $+30\text{ dB}$ để một số câu quá dễ không chi phối toàn bộ gradient của batch:
  $$\mathcal{L}_{\text{SI-SNR}}(s, \hat{s}) = -\min\left(30.0, \, 10 \log_{10} \frac{\Vert\alpha s\Vert^2}{\Vert\alpha s - \hat{s}\Vert^2 + \epsilon}\right), \quad \alpha = \frac{\langle \hat{s}, s \rangle}{\Vert s\Vert^2 + \epsilon}$$
* **Auxiliary Magnitude Loss & Tổ hợp tổng:**
  * Tính $|\text{STFT}(\cdot)|$ với `n_fft = 512`, `hop_length = 128`, `win_length = 512`, cửa sổ `hann_window` (kiểm tra đối chiếu chính xác với hàm loss trong `references/SepReformer` qua `test_parity_loss.py` sao cho sai khác $< 10^{-4}\text{ dB}$).
  * Tổng hợp: $\hat{\mathcal{L}} = (1 - \alpha(e)) \mathcal{L}_{\text{main}} + \alpha(e) \frac{1}{4} \sum_{r=1}^{4} \mathcal{L}_r$, với $\alpha(e) = 0.4$ cố định trong $100$ epoch đầu, sau Epoch 100 giảm nhân $0.8$ mỗi $5$ epochs.
* **Cấu hình Optimizer & Scheduler (`configs/a0_sepreformer_b.yaml`):**
  * `epochs: 200`, `batch_size: 2` (cố định), `grad_clip_max_norm: 5.0`.
  * `AdamW`: `lr = 1.0e-3`, `betas = (0.9, 0.999)`, `weight_decay = 0.01`.
  * Warm-up tuyến tính trong Epoch 1; khóa cứng `lr = 1.0e-3` đến hết Epoch 50 (`start_scheduling_epoch: 50`); từ Epoch 51 bật `ReduceLROnPlateau(mode='min', factor=0.8, patience=3)`.

---

## 5. ĐẶC TẢ TỐI ƯU VẬN HÀNH TRÊN 1× RTX 5050 (8 GB VRAM)

Khi tự viết `trainer.py` và `dataset.py` từ đầu cho thẻ **RTX 5050 (8 GB VRAM)**, bạn có lợi thế lớn là chủ động tích hợp sẵn cơ chế tiết kiệm bộ nhớ ngay trong kiến trúc code mà không làm thay đổi toán học của mô hình:

### 5.1. Bảo toàn tuyệt đối `batch_size = 2`
* Các lớp `BatchNorm1d` trong Downsampling, CLA và Speaker Split phụ thuộc trực tiếp vào kích thước batch vật lý trên GPU.
* **Quy tắc cứng:** Giữ nguyên `batch_size = 2` xuyên suốt quá trình train. Không giảm xuống `batch_size = 1` (kể cả khi cộng dồn gradient) để bảo vệ thống kê `BatchNorm1d`.

### 5.2. Tích hợp Chống tràn 8 GB VRAM trực tiếp vào `trainer.py`
1. **Giải phóng VRAM hệ điều hành & Phân mảnh bộ nhớ:**
   * Chạy ở chế độ Headless CLI (hoặc tắt toàn bộ ứng dụng đồ họa chiếm GPU) để dành $\ge 7.6\text{ GB}$ VRAM trống cho tiến trình Python.
   * Đặt cứng hoặc thiết lập trước khi chạy: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
2. **Quản lý vòng đời Tensor trong bước Train/Valid:**
   * Trong `trainer.py`, không lưu giữ tensor đồ thị tính toán vào list log (`loss.item()`, `del outputs, loss` ngay sau `optimizer.step()`).
   * Bọc toàn bộ hàm `validate()` và `evaluate()` bằng `@torch.inference_mode()` (tiết kiệm VRAM tốt hơn cả `torch.no_grad()`).
   * Gọi `torch.cuda.empty_cache()` ngay trước khi bước vào vòng lặp Validation và ngay sau khi kết thúc Validation (do các câu trong tập `cv`/`tt` có thể dài hơn $4\text{ giây}$ tạo đỉnh bộ nhớ tạm thời).
   * Trong `DataLoader`: Đặt `num_workers = 2`, `pin_memory = True`, `persistent_workers = False` để giảm áp lực bộ nhớ đệm.
3. **Bật cờ tăng tốc `TF32` trên nhân Blackwell:**
   * Thiết lập ngay đầu `train.py` thông qua khóa cấu hình `runtime.tf32: true`:
     ```python
     torch.backends.cuda.matmul.allow_tf32 = True
     torch.backends.cudnn.allow_tf32 = True
     ```
   * Giữ cố định cờ này cho `A0` và cho mọi cải tiến `B1/B2/B3` sau này. *(Chỉ trong trường hợp bất khả kháng vẫn bị OOM trên 8 GB VRAM với câu dài 6 giây, mới thêm tùy chọn `gradient_checkpointing` cho các khối Global/Local Block — cách này giúp giảm mạnh VRAM activation mà vẫn giữ chính xác 100% toán học `FP32/TF32`, an toàn hơn nhiều so với ép kiểu nửa độ chính xác cho hàm STFT/SI-SNR).*

### 5.3. Cơ chế Tự phục hồi (Fault-Tolerant Checkpointing) cho Lịch chạy Dài ngày
Do 1 thẻ RTX 5050 chạy tuần tự `13,019 steps/epoch` $\times$ `200 epochs` sẽ mất nhiều ngày liên tục cho mỗi seed, module `src/utils/checkpoint.py` phải đảm bảo:
* Ghi checkpoint theo cơ chế **Atomic Save** (lưu ra file tạm `last.pth.tmp` rồi `os.replace` sang `last.pth`) để nếu mất điện đúng lúc đang ghi ổ cứng thì file checkpoint trước đó không bị hỏng.
* Nội dung gói `last.pth` lưu đầy đủ: `epoch`, `model`, `optimizer`, `scheduler`, `alpha`, `best_valid_loss`, và toàn bộ trạng thái bộ sinh số ngẫu nhiên (`torch`, `cuda`, `numpy`, `random`).
* Tự động xoay vòng file lưu trữ để tiết kiệm ổ cứng: chỉ giữ `last.pth`, `best_valid.pth`, mốc kiểm tra giữa chừng `epoch_100.pth`, mốc đối chiếu bài báo `epoch_180.pth` và **5 checkpoints cuối cùng** (`epoch_196.pth` $\rightarrow$ `epoch_200.pth`).

---

## 6. LỘ TRÌNH THỰC THI TUẦN TỰ & CÁC CỔNG KIỂM TRA (GATED ROADMAP)

Không chuyển sang giai đoạn kế tiếp nếu chưa vượt qua cổng kiểm tra (Gate) của giai đoạn hiện tại:

| Giai đoạn | Hạng mục công việc trong `sepre_project/` (1× RTX 5050) | Cổng kiểm tra bắt buộc (Verification Gate) |
| :--- | :--- | :--- |
| **GĐ 0.1: Xây dựng Data Pipeline** | Viết `segment_prep.py` tạo tập `wsj0_2mix_min_segment` và sinh bộ `tr.scp`, `cv.scp`, `tt.scp`. | Đối chiếu danh sách khóa với `.scp` trong `references/SepReformer`: khớp tuyệt đối **`26,038` mẫu train**, **`6,546` mẫu cv**, **`3,000` mẫu tt**. |
| **GĐ 0.2: Xây dựng Model, Loss & Kiểm thử Parity** | Viết toàn bộ `models/`, `losses/`, `weight_mapper.py`, `profiler.py` và chạy bộ `pytest` đối chiếu với `references/SepReformer`. | 1. `pytest` xanh 100%: Output khớp code gốc ($\max\Delta < 10^{-5}$), Loss khớp tới $10^{-4}\text{ dB}$.<br>2. `profiler.py` báo đúng **`14,147,840`** tham số inference (`14,691,584` kèm aux) và **`20.0 G MACs/s`**. |
| **GĐ 0.3: Kiểm định Tập Test bằng Trọng số gốc (0 GPU-giờ train)** | Dùng `weight_mapper.py` nạp `epoch.0180.pth` của tác giả gốc vào model tự viết, chạy `evaluate.py` trên 3,000 câu `tt`. | Đạt **$\approx 23.8 - 23.9\text{ dB}$ SI-SNRi**. *(Xác nhận toàn bộ code kiến trúc tự viết, tập `tt` và công thức tính điểm của bạn chuẩn 100% trước khi tốn điện train).* |
| **GĐ 0.4: Benchmark 1 Epoch trên RTX 5050** | Chạy thử trọn vẹn Epoch 1 + Validation của `a0_sepreformer_b.yaml` (`batch_size = 2`) và kiểm thử lệnh `--resume` sang đầu Epoch 2. | 1. Peak VRAM $< 7.8\text{ GB}$, không OOM ở câu dài nhất.<br>2. Ghi nhận chính xác số phút/epoch để lập lịch chạy thực tế cho 180–200 epochs.<br>3. `--resume` khôi phục mượt mà không lệch LR/step. |
| **GĐ 1A: Huấn luyện Baseline A0 — Seed 1** | Chạy huấn luyện hoàn chỉnh `a0_sepreformer_b.yaml` với `seed: 42` đến Epoch 200. Đánh giá tại `epoch_180`, `epoch_200`, `best_valid` và bản trung bình 5 checkpoints cuối. | **Cổng 1A:** SI-SNRi trên tập `tt` đạt **$\ge 23.6\text{ dB}$** (tiệm cận $23.8\text{ dB}$). Nếu $< 23.6\text{ dB}$, dừng lại rà soát log gradient/LR/dataloader trước khi chạy tiếp. |
| **GĐ 1B: Huấn luyện Baseline A0 — Seed 2** | Sau khi Seed 1 đạt chuẩn, chạy tiếp tiến trình thứ hai với `seed: 123` trên cùng cấu hình. Lưu file điểm chi tiết từng câu trong 3,000 câu `tt`. | **Cổng Nghiệm thu Baseline:** Trung bình 2 seed đạt **$\ge 23.6\text{ dB}$** ($\text{mean} \pm \text{std}$). Hoàn tất nền móng vững chắc để bắt đầu code `B1_promptfilm_v2` ngay trong `src/models/splitters.py`. |

---

## 7. QUY CHUẨN BÁO CÁO KẾT QUẢ KHOA HỌC

1. **Minh bạch và nhất quán loại Checkpoint:** Báo cáo thống nhất cùng một tiêu chí chọn checkpoint (ví dụ: `epoch_180` theo công bố gốc hoặc `best_valid`) trên toàn bộ bảng kết quả sau này. Kết quả từ trung bình 5 checkpoints cuối (`avg_last5`) phải được tách thành một dòng riêng biệt.
2. **Đo lường độ phức tạp đúng chuẩn:** Trong mọi bảng so sánh, báo cáo số tham số suy luận không tính nhánh phụ (**`14.15M`**) và số phép tính trên đúng **1 giây âm thanh** không tính nhánh phụ (**`20.0 G MACs/s`**).
3. **Lưu trữ dữ liệu cho Kiểm định Thống kê:** Script `evaluate.py` bắt buộc xuất ra file CSV/JSON lưu điểm SI-SNRi của từng câu riêng lẻ trong 3,000 câu tập `tt` (`utt_id, sisnri, sdri`) ở mỗi seed, làm dữ liệu gốc để thực hiện *paired t-test* khi bạn triển khai các cải tiến ở giai đoạn tiếp theo.

---

## PHỤ LỤC: CHI TIẾT ĐỐI CHIẾU TỪ MÃ NGUỒN CHÍNH THỨC `SepReformer_Base_WSJ0`

Trong quá trình kiểm tra mã nguồn tham khảo `references/SepReformer/models/SepReformer_Base_WSJ0`, một số chi tiết hiện thực chính xác của tác giả gốc đã được ghi nhận để bảo đảm 100% tương đương số học:

1. **Độ dài cắt đoạn trong DataLoader (`dataset.max_len`):** Tập `min_segment` giữ nguyên câu $\le 6\text{ s}$ (`48,000` mẫu) và cắt câu $> 6\text{ s}$ thành các đoạn $4\text{ s}$, sau đó `MyDataset._direct_load` dùng `max_len: 32000` (4 s) để random crop các câu $> 4\text{ s}$ trong lúc `train` và `valid`, còn `test` giữ nguyên độ dài gốc (chỉ cắt phần dư `% 4` cho vừa stride của `AudioEncoder`).
2. **`ReduceLROnPlateau.patience`:** Văn bản spec mục 4.4 ghi `patience=3`, còn `models/SepReformer_Base_WSJ0/configs.yaml` chính thức dùng `patience: 2` (`mode: "min"`, `factor: 0.8`, `min_lr: 1.0e-10`). `configs/a0_sepreformer_b.yaml` giữ `patience: 2` để bám sát công thức gốc (có chú thích rõ trong file YAML).
3. **Cơ chế Auxiliary Heads trong `model.py`:** `Separator` trả về `each_stage_outputs` tại đầu vào của 4 decoder stages (kích thước thời gian từ thô đến tinh). Trong `Model.forward()`, mỗi `each_stage_output` được `F.interpolate(..., size=encoder_output.shape[-1], mode='nearest')` trước khi đi qua `out_layer_bn[idx]` (`masking=True`, `ReLU` gate nhân với `encoder_output`) và `decoder_bn[idx]` (`AudioDecoder(kernel_size=16, stride=4)`).
4. **`SpkSplitStage` chia sẻ:** Chỉ có **1** `spk_split_block` duy nhất được dùng chung cho cả 4 đường `skip` của encoder và đầu ra `bottleneck_G`.
5. **Windows CUDA Allocator:** PyTorch trên Windows WDDM không hỗ trợ `expandable_segments:True` (chỉ có trên Linux); trên Windows sử dụng `max_split_size_mb:128` làm fallback an toàn trong `PYTORCH_CUDA_ALLOC_CONF`.
6. **Đo đạc thực tế trên `1× RTX 5050 Laptop GPU (8 GB VRAM)` (`batch_size = 2`, `TF32` bật):**
   - Với `T = 32000` (4 s) và `gradient_checkpointing = false`, bộ nhớ đỉnh lên tới **11.635 GB** (vượt 8 GB VRAM vật lý khiến Windows WDDM tràn sang RAM hệ thống, tốc độ tụt xuống **~17.2 s/step**).
   - Bật `runtime.gradient_checkpointing: true` ở cấp stage (`SepEncStage` / `SepDecStage`, kèm cơ chế chống cập nhật lặp `BatchNorm1d` trong lúc recompute ở backward) giảm VRAM đỉnh xuống còn **4.732 GB** và tăng tốc **14.1×** lên **~1.22 s/step** (suy luận test 12 s chỉ tốn **1.091 GB** VRAM), bảo toàn tuyệt đối `batch_size = 2` và toán học FP32/TF32.
