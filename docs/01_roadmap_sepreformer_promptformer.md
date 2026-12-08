# Lộ trình: tái lập SepReformer-B và cải tiến PromptFormer

> **Nguồn:** `Nov 25, 2026 · @SOC MSE AI` (Chuyển thể đầy đủ từ tài liệu PDF 10 trang)
>
> **Cập nhật hạ tầng phần cứng (Hardware Adaptation Note):**
> - Tài liệu gốc thiết kế lịch chạy cho `2× RTX 5090` (chạy song song 2 job độc lập trên GPU 0 và GPU 1).
> - Hạ tầng thực tế của dự án đã được điều chỉnh thành **`1× NVIDIA GeForce RTX 5050 (8 GB VRAM, kiến trúc Blackwell sm_120)`**.
> - Do đó, toàn bộ các thí nghiệm được chuyển sang **thực thi tuần tự trên 1 GPU (Sequential Single-GPU Execution)**, giữ nguyên tuyệt đối `batch_size = 2` (không dùng `DataParallel`, không hạ xuống `batch_size = 1` để bảo vệ thống kê `BatchNorm1d`), bật `TF32` (`runtime.tf32: true`), áp dụng quản lý vòng đời tensor chặt chẽ (`inference_mode`, `empty_cache`, `set_to_none=True`) và checkpointing chống mất dữ liệu (atomic save) cho lịch chạy dài ngày. Chi tiết kỹ thuật xem tại [02_spec_sepreformer_b_a0_rtx5050.md](./02_spec_sepreformer_b_a0_rtx5050.md).
>
> **Cập nhật bộ dữ liệu benchmark chính (Benchmark Dataset Update Note):**
> - Do không có quyền truy cập bộ dữ liệu bản quyền LDC `WSJ0-2mix`, dự án chuyển sang benchmark chính thức trên toàn bộ tập mở **Libri2Mix (`train-100` `min_segment`, `8 kHz`, `mix_clean`)** theo đúng danh sách `.scp` của SepReformer (`39,077` mẫu train / `4,062` mẫu dev / `3,000` mẫu test).
> - Mốc đối chiếu từ lộ trình trên Libri2Mix: **SepReformer-B đạt `21.7 dB` SI-SNRi** (so với bản thảo PromptFormer-B đạt `20.51 dB` khi chạy trên bản chuẩn 13,900 mẫu chưa `min_segment`).

---

## 1. Bản đồ tài liệu và thứ tự đọc

Nên đọc **SepReformer** trước vì nó là baseline, sau đó đến **PromptFormer**, rồi **SR-CorrNet**. **vLLM** nằm ngoài mạch độ chính xác tách tiếng nên để cuối cùng.

| Thứ tự | File | Là gì | Vai trò với bạn | Đọc phần nào |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `96323.pdf` + [arXiv:2406.05983](https://arxiv.org/abs/2406.05983) + code | SepReformer (NeurIPS 2024), ĐH Sogang | **Baseline.** Mọi con số đều phải so với nó | Slide trước. Sau đó đọc paper mục 3–4, Bảng 1, 3, 5. Đối chiếu với `models/SepReformer_Base_WSJ0` |
| **2** | `PromptFormer.pdf` + repo | Bản thảo cải tiến SepReformer | Phần việc bạn cần tái lập và làm tốt hơn | Mục 3 (3 module), Bảng 5–7. Đọc như một "diff" so với SepReformer |
| **3** | `2603.29097v2.pdf` ([arXiv:2603.29097](https://arxiv.org/abs/2603.29097)) | SR-CorrNet (3/2026), cùng nhóm tác giả SepReformer | Related work mạnh nhất: đưa SepRe sang miền TF, split bằng attractor | Mục III-D (split), III-E (multi-loss), Bảng I–III, V |
| **4** | `2309.06180v1.pdf` ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)) | vLLM / PagedAttention (SOSP 2023) | Quản lý bộ nhớ KV-cache khi serve LLM. Không ảnh hưởng độ chính xác tách tiếng | Chỉ đọc nếu thầy muốn hướng inference hiệu quả (streaming, audio dài) |

> **Câu hỏi mở:** thầy đưa paper vLLM với mục đích gì? Nên hỏi lại trước khi dành thời gian cho nó.

Có hai bài ngoài danh sách cần đọc ngay sau bước 2:
- **SepTDA** (ICASSP 2024, `arXiv:2401.12473`) là công trình gần nhất với Prompt-FiLM: `learned queries → cross-attention → FiLM`.
- **FLASepformer** (Interspeech 2025, `arXiv:2508.19528`) cho con số tái lập SepReformer-B của một nhóm độc lập (**23.6 dB**).

---

## 2. Bối cảnh nghiên cứu: ai đã cải tiến gì

SepReformer vẫn là baseline time-domain chuẩn. Tuy nhiên, ở cùng cỡ mô hình, các mô hình miền TF đã vượt nó, và ý tưởng split bằng query của PromptFormer đã xuất hiện từ trước.

```mermaid
flowchart LR
    subgraph Q["Nhánh query / attractor split"]
        SepEDA["SepEDA<br/>(2022 · EDA)"] --> SepTDA["SepTDA<br/>(2024 · query + FiLM)"]
    end

    subgraph TD["Time-domain"]
        SepFormer["SepFormer<br/>(2021 · late split)"] --> SepReformer["SepReformer<br/>(2024 · baseline)"]
        SepReformer --> PromptFormer["PromptFormer<br/>(bản thảo, 3 module)"]
    end

    subgraph TF["Miền time-frequency"]
        TFGridNet["TF-GridNet<br/>(2023)"] --> TFLoco["TF-Locoformer<br/>(2024)"]
        TFLoco --> TISDiSS["TISDiSS<br/>(2025 · kiểu SepRe)"]
    end

    SepTDA -. "ý tưởng gần, chưa được cite" .-> PromptFormer
    SepTDA -- "attractor split" --> SRCorrNet["SR-CorrNet<br/>(2026 · SepRe miền TF)"]
    SepReformer -- "ý tưởng SepRe" --> SRCorrNet
    TFLoco -- "khối TF dual-path" --> SRCorrNet
```

**Đọc sơ đồ theo mũi tên:** PromptFormer sửa SepReformer. Ý tưởng split bằng query đi từ SepEDA sang SepTDA, và SR-CorrNet đã ghép nó vào SepRe trên miền TF. Hai nhánh tối ưu tốc độ của SepReformer là **FLASepformer** (thay attention bằng linear attention) và **PRESS** (early exit); hai bài này không vẽ trong sơ đồ.

---

## 3. So sánh hiệu năng: PromptFormer-B (23.45 dB) vs SepReformer-B (23.8 dB)

*SI-SNRi (dB) trên WSJ0-2mix, không dùng dynamic mixing (`T` = time-domain, `TF` = time-frequency). Số lấy từ bảng kết quả của từng paper; PromptFormer lấy từ bản thảo, Bảng 3 và 5.*

| Miền | Mô hình | SI-SNRi (dB) | Ghi chú |
| :--- | :--- | :---: | :--- |
| TF | TISDiSS (8 lần lặp) | **25.2** | Lặp reconstructor dùng chung trọng số |
| TF | TF-MossFormer-L | 24.4 | |
| T | SepReformer-M | 24.2 | |
| TF | TF-Locoformer-L | 24.2 | |
| TF | SR-CorrNet-B | 24.1 | |
| T | SepTDA | 24.0 | |
| TF | TISDiSS (3 lần lặp) | 23.9 | ~8M tham số |
| T | **SepReformer-B (paper)** | **23.8** | **Baseline chuẩn** |
| T | **SepReformer-B (FLASepformer tái lập)** | **23.6** | **Ngưỡng tái lập độc lập** |
| TF | TF-Locoformer-M | 23.6 | |
| TF | SR-CorrNet-S | 23.6 | |
| T | FLA-SepReformer-B | 23.5 | |
| T | **PromptFormer-B (bản thảo)** | **23.45** | Vẫn thấp hơn SepReformer-B 0.35 dB |
| T | **PromptFormer A0 (tái lập)** | **23.26** | Cần đưa lên đường tái lập 23.6–23.8 dB |

Ở cùng cỡ khoảng 14M tham số, các mô hình TF như SR-CorrNet-B và TISDiSS đã vượt SepReformer-B. TISDiSS chỉ cần 8M tham số, nhưng đánh đổi bằng MACs lớn hơn nhiều. **Mục tiêu trước mắt là đưa A0 lên đường tái lập 23.6–23.8 dB.**

---

## 4. Gap hiện tại và hướng đóng góp

Khoảng trống rõ nhất cho bạn là **điều kiện hoá split theo từng frame**. Tuy vậy, nó chỉ có giá trị khi baseline đã được tái lập đúng ($\approx 23.8\text{ dB}$) và kết quả được báo cáo qua nhiều seed.

| Gap | Bằng chứng | Đóng góp khả thi | Rủi ro |
| :--- | :--- | :--- | :--- |
| **1. Tái lập baseline** | SepReformer-B báo 23.8 dB. FLASepformer tái lập được 23.6, PromptFormer A0 được 23.26. Chi tiết `min_segment` chỉ có trong scp, không có trong paper | Recipe tái lập công khai, mỗi bước có kiểm tra | Thấp. Đây là điều kiện bắt buộc, chưa phải điểm mới |
| **2. Split cố định theo thời gian** | SepTDA, SR-CorrNet và PromptFormer v1 đều phát một vector cho mỗi speaker rồi dùng chung cho mọi frame | **Prompt-FiLM v2:** mỗi frame đọc bộ nhớ prompt, sinh $\gamma(t), \beta(t)$. Có ablation cùng số tham số giữa frame-wise và time-invariant (+170k tham số, +0.6 G/s so với A0) | Trung bình. Mức tăng có thể nhỏ hơn dao động giữa các seed |
| **3. Time-domain yếu khi có nhiễu và vang** | WHAMR!: SepReformer-L+DM 17.2 dB, SR-CorrNet-B 19.7 dB, TISDiSS 19.6 dB | Đưa thông tin tương quan/khung dài vào nhánh time-domain | Cao. Cần nhiều GPU hơn |
| **4. Nén rồi upsample trong EGA** | FLASepformer bỏ hẳn pool/upsample bằng linear attention. CATU của PromptFormer chỉ tăng +0.1 dB | So sánh CATU với linear attention ở cùng số MACs | Trung bình |
| **5. Scale lúc inference** | TISDiSS lặp reconstructor dùng chung trọng số để đổi tốc độ lấy chất lượng (23.9 → 25.2 dB) | Thử với decoder của SepReformer | Cao. Phải đổi kiến trúc |
| **6. Thống kê** | Hầu hết các bài chỉ chạy 1 seed. Bảng Np của PromptFormer dao động tới 2.8 dB | Báo cáo mean ± std qua 2–3 seed, kèm paired test theo từng utterance | Thấp |

> **Đề xuất:** dùng **dòng 1** và **dòng 2** làm trục của bài, **dòng 6** là chuẩn báo cáo. Các dòng còn lại là hướng mở rộng nếu còn thời gian và GPU.

---

## 5. Chẩn đoán: vì sao A0 chỉ đạt 23.26 dB

Nguyên nhân khả dĩ nhất là **dữ liệu train và lịch LR khác với recipe gốc**, chứ không phải kiến trúc. Bảng dưới so sánh code chính thức của SepReformer với repo PromptFormer (commit `ffe4c81`).

| Hạng mục | SepReformer chính thức | Repo PromptFormer | Ảnh hưởng dự kiến |
| :--- | :--- | :--- | :--- |
| **Tập train** | `wav8k/min_segment`: **26,038** mẫu train, **6,546** mẫu cv. Câu $\le 6\text{ s}$ giữ nguyên, câu dài hơn cắt thành đoạn 4 s | WSJ0-2mix chuẩn 20,000/5,000, random crop 4 s | **Cao.** Ít hơn 23% bước cập nhật mỗi epoch (10,000 so với 13,019 ở batch 2), và mỗi epoch bỏ phí phần lớn các câu dài |
| **Bắt đầu `ReduceLROnPlateau`** | Chỉ sau epoch 50 (`start_scheduling: 50`) | Ngay sau 1000 bước warmup | **Cao.** LR có thể bị giảm từ những epoch đầu |
| **Aux loss** | SI-SNR trên magnitude, một độ phân giải `512/128` cho cả 4 stage, $\alpha = 0.4$ giảm sau epoch 100 | Code public dùng 3 độ phân giải `256/512/1024`. Code của A0 không có trong repo | **Trung bình.** Cần kiểm tra A0 đã dùng loss nào |
| **Kiến trúc A0** | **14,691,584** tham số (tính cả aux heads) | Paper ghi 14.955M, dư đúng **263,680** = một `SpkSplitStage` nữa | Cần kiểm tra: có một khối split thừa (dùng hoặc không dùng) trong A0 |
| **Seed** | Code không đặt seed, chạy 1 lần | `seed: 42`, chạy 1 lần | Dao động 0.1–0.2 dB là bình thường |
| **Checkpoint báo cáo** | Checkpoint được phát hành là **epoch 180** | Chưa nói rõ | Nhỏ. Chỉ cần thống nhất giữa các hệ |

### Lưu ý kiểm tra nhanh & các điểm đã kiểm chứng
- **Kiểm tra đầu tiên (0 GPU-giờ train):** chuyển checkpoint chính thức `epoch.0180.pth` sang định dạng A0 rồi chạy test trên `tt` set:
  - Nếu ra khoảng **23.8 / 23.9 dB**: dữ liệu test và cách đánh giá đều đúng. Gap nằm ở phần training.
  - Nếu thấp hơn: kiểm tra lại cách tạo `tt` set (bản `min`, `8 kHz`) trước khi train bất cứ thứ gì.
- **Bug trong code gốc SepReformer:** `engine.py` của bản Base truyền `self.wandb_run`, một thuộc tính không tồn tại — code sẽ lỗi ngay cuối epoch 1 nếu không sửa (và `valid_loss_best` khởi tạo sai bên trong vòng lặp epoch).
- **Đã kiểm chứng trong patch:** nạp trọng số chính thức (sau khi chuyển đổi) vào cấu hình A0 thì output giống hệt code gốc (sai khác bằng 0), và hai hàm loss khớp nhau tới `1e-4 dB`. Như vậy, nếu A0 train lại vẫn thấp thì nguyên nhân nằm ở dữ liệu hoặc lịch train, không phải ở kiến trúc.
- **Libri2Mix cũng bị lệch tương tự:** Scp chính thức dùng `min_segment train-100` với **39,077** mẫu, trong khi bản chuẩn chỉ có **13,900**. Đây nhiều khả năng là lý do SepReformer-B đạt 21.7 dB còn PromptFormer-B chỉ đạt 20.51 dB trên Libri2Mix.

---

## 6. Paper PromptFormer lệch với code ở đâu

Nếu đếm đúng (bỏ aux heads, tính MACs cho mỗi giây), PromptFormer **rẻ hơn** SepReformer-B: **19.3 so với 20.0 G/s**. Trong khi đó, Bảng 3 của bản thảo đang khiến nó trông đắt gấp 2.2 lần. Các số dưới đây đo bằng `torch.utils.flop_counter` và `ptflops` trên code chính thức và code public.

### Bảng kiểm toán Tham số và MACs

| Mô hình | Tham số inference | Tham số + aux heads | MACs inference, 1 s | MACs + aux heads, 2 s |
| :--- | :---: | :---: | :---: | :---: |
| **SepReformer-B chính thức** | `14,147,840` | `14,691,584` | `20.0 G` | `44.7 G` (`ptflops 45.1`) |
| **PromptFormer public, Np = 16** | `14,166,616` | `14,710,360` | `19.3 G` | `43.3 G` |
| **PromptFormer, Np = 32** | `14,172,760` | `14,716,504` | `19.3 G` | — |

> Con số `"A0 = 45.0 G/s"` trong paper thực ra là **MACs của 2 giây, tính cả aux heads**. Con số `"PromptFormer-B = 14.981M"` bằng đúng `14,716,504 + 263,680`, tức có thêm một khối split thừa.

### Bảng đối chiếu Paper vs Code public

| Điểm | Paper nói | Code public | Cần làm |
| :--- | :--- | :--- | :--- |
| **Prompt-FiLM** | Mỗi scale một module (Eq. 4, 8), `Np = 32`, `H + γ⊙LN(H) + β` | Một module dùng chung cho mọi scale, `Np = 16`, `H(1+γ)+β` + refine conv + `time_gate` | Viết lại mục 3.3 theo đúng code đã chạy |
| **`time_gate`** | Không nhắc tới | Trung bình bằng `1 + 1/L`, gần như hằng số | Bỏ, hoặc thay bằng FiLM theo frame (v2) |
| **Loss "scale-aware"** | Mỗi stage một độ phân giải (`2048 → 256`), SC + log-mag, dùng lại $\pi^*$ | Cùng `256/512/1024` cho mọi stage, SI-SNR-mag, PIT riêng từng stage | Chạy đúng mô tả (patch có sẵn), hoặc sửa mô tả cho khớp với cái đã chạy |
| **CATU** | Thay nearest trong EGA | Đúng như mô tả. Upsample $\times 2$ giữa các stage decoder vẫn là nearest | Có thể mở rộng sang decoder |
| **Bảng 1 & 2, mục 4 & 5** | Hai bảng STFT giống nhau, hai mục "Experimental Setup" | — | Gộp lại |

---

## 7. Kế hoạch thí nghiệm (Gốc 2× RTX 5090 → Chuyển đổi sang 1× RTX 5050)

Mỗi GPU chạy một job, **`batch_size = 2`**, đúng như recipe gốc. Không dùng `DataParallel`, vì mô hình có `BatchNorm` và `batch 2` chia cho 2 GPU sẽ làm khác thống kê BN. Mỗi giai đoạn có một cổng kiểm tra; **không qua cổng thì không đi tiếp**.

*(Trên 1× RTX 5050 8 GB VRAM: chạy tuần tự job ở cột GPU 0 rồi đến cột GPU 1 cho từng giai đoạn.)*

| Giai đoạn | Việc A (GPU 0 trong bảng gốc) | Việc B (GPU 1 trong bảng gốc) | Cổng kiểm tra |
| :--- | :--- | :--- | :--- |
| **0. Chuẩn bị (không train)** | Tạo `min_segment` bằng `segment_prep.py`, so khóa với `.scp` chính thức | Chuyển `epoch.0180.pth` rồi test, chạy `pytest`, chạy `profiler.py` | Đúng **26,038 / 6,546** khóa. Checkpoint chính thức đạt $\approx 23.8\text{ dB}$ trên `tt` |
| **1. Baseline** | `A0_sepreformer_b`, seed 1 (`42`) | `A0_sepreformer_b`, seed 2 (`123`) | Trung bình $\ge 23.6\text{ dB}$. Nếu không đạt, dừng lại để điều tra |
| **2. Đóng góp chính** | `B1_promptfilm_v2`, seed 1 | `A1_prompt_v1`, seed 1 | So với A0 ở epoch 100: `B1 - A0 ≥ +0.1 dB` thì chạy tiếp seed 2 |
| **3. Ablation** | `B2_promptfilm_v2_static` (time-invariant, cùng số tham số, rẻ hơn 0.4 G/s) | `B3_promptfilm_v2_catu` (+ CATU trong EGA và decoder) | `B1 > B2` thì đủ bằng chứng cho ý "theo frame" |
| **4. Loss và seed còn lại** | `A2_prompt_v1_scaleaware` (loss đúng mô tả paper) | Seed 2 của cấu hình tốt nhất | Mỗi dòng trong bảng chính có $\ge 2$ seed |
| **5. Dataset khác** | WHAM!, WHAMR!: A0 và cấu hình tốt nhất | Libri2Mix: A0 và cấu hình tốt nhất | Cùng recipe, chỉ đổi `scp_dir` |

### Ghi chú kỹ thuật
- GPU kiến trúc **Blackwell** (`RTX 5090` / `RTX 5050`) cần **PyTorch $\ge 2.7$ bản CUDA 12.8 (`cu128`)**. File `requirements.txt` của SepReformer (`torch 2.1.2`) không chạy được trên card này.
- Đo thời gian epoch 1 trước rồi mới chốt lịch. Nếu bật `runtime.tf32: true` cho nhanh hơn thì phải bật cho mọi cấu hình, kể cả A0.
- Báo cáo cùng một loại checkpoint cho mọi hệ (epoch cuối, hoặc best-valid). Trung bình 5 checkpoint cuối (`average_checkpoints`) hoặc EMA phải báo cáo thành dòng riêng.
- Với 1× RTX 5050 (8 GB VRAM): bảo toàn `batch_size = 2`, bật `tf32`, dùng `inference_mode` + `empty_cache` quanh validation và cơ chế checkpoint atomic + rolling retention.

---

## 8. Checklist sửa bản thảo PromptFormer

- [ ] Chạy lại A0 với recipe gốc và cập nhật Bảng 5. Nếu A0 vẫn `< 23.6 dB` thì giải thích rõ lý do trong paper.
- [ ] Bỏ claim "state-of-the-art" cho đến khi có số vượt SepReformer-B (23.8 dB) ở cùng điều kiện.
- [ ] Báo cáo MACs cho 1 s, không tính aux heads ($\approx 19.3\text{ G/s}$), và tham số inference ($\approx 14.17\text{M}$).
- [ ] Tìm và bỏ khối `263,680` tham số thừa trong các cấu hình A0–A3, rồi đếm lại.
- [ ] Viết lại mục 3.3 cho khớp code: module dùng chung, `Np`, refine conv, `time_gate`.
- [ ] Viết lại mục 3.5 cho khớp loss đã chạy: SI-SNR-mag hay SC + log-mag, độ phân giải theo stage hay dùng chung, $\pi^*$ hay PIT riêng.
- [ ] Cite và phân biệt với SepTDA (learned queries + FiLM), SR-CorrNet (attractor split trong SepRe), Wave-U-Net (learned upsampling), FLASepformer (bỏ pool/upsample).
- [ ] Báo cáo `mean ± std` qua $\ge 2$ seed cho Bảng 5–7, kèm paired t-test theo utterance trên 3,000 câu `tt`.
- [ ] Chạy lại Bảng 7 (`Np`) với $\ge 2$ seed. Kết quả 20.6 dB ở `Np = 1` nhiều khả năng là do tối ưu không ổn định, chưa chắc là do dung lượng.
- [ ] Gộp hai mục "Experimental Setup" và hai bảng STFT trùng nhau. Điền các trích dẫn đang là `"[?]"`.
- [ ] Libri2Mix: SepReformer-B (21.7 dB) được train trên `min_segment train-100` (39,077 mẫu). Chạy lại PromptFormer trên cùng dữ liệu đó trước khi so sánh.
- [ ] Giải thích vì sao PromptFormer-L (17.01 dB) thấp hơn B (17.28 dB) trên WHAM! dù có DM.

---

## 9. Nguồn tham khảo

- **SepReformer:** Separate and Reconstruct ([arXiv:2406.05983](https://arxiv.org/abs/2406.05983)) và code chính thức (`dmlguq456/SepReformer`)
- **SR-CorrNet:** ([arXiv:2603.29097](https://arxiv.org/abs/2603.29097)) và repo `SR_CorrNet_SS`
- **PromptFormer repo** (bản thảo)
- **SepTDA:** Transformer Decoder-based Attractor ([arXiv:2401.12473](https://arxiv.org/abs/2401.12473))
- **FLASepformer:** ([arXiv:2508.19528](https://arxiv.org/abs/2508.19528))
- **TISDiSS:** ([arXiv:2509.15666](https://arxiv.org/abs/2509.15666))
- **TF-Locoformer:** ([arXiv:2408.03440](https://arxiv.org/abs/2408.03440))
- **TF-MossFormer:** ([arXiv:2607.21128](https://arxiv.org/abs/2607.21128))
- **PRESS:** Probabilistic Early Exits ([arXiv:2507.09768](https://arxiv.org/abs/2507.09768))
- **Wave-U-Net:** ([arXiv:1806.03185](https://arxiv.org/abs/1806.03185))
- **vLLM / PagedAttention:** ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)) — file thầy đưa

*Các số tham số và MACs trong tài liệu này được đo trực tiếp trên code chính thức và code public. Các số SI-SNRi lấy từ bảng kết quả của từng paper.*
