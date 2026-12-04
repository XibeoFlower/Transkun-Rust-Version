# Transkun-Rust-Version

**Language / Ngôn ngữ:** [English](#english) · [Tiếng Việt](#tiếng-việt)

---

<a id="english"></a>

# 🇬🇧 English

Piano audio → MIDI transcription with **Transkun V2** (Y. Yan, Z. Duan), written in pure Rust and run on the CPU
with [`rten`](https://github.com/robertknight/rten). **No Python or PyTorch is needed at run time.**

The Rust code was extracted from the `neothesia-ai` crate of [Neothesia](https://github.com/PolyMeilex/Neothesia)
and turned into a standalone crate, with the missing model-export script added.

## Contents

- [Download the model](#en-model)
- [Quick start](#en-quick-start)
- [Use as a library](#en-lib)
- [How it works](#en-how)
- [Re-export the model yourself](#en-export)
- [Project layout](#en-layout)
- [Verification](#en-verify)
- [Credits & license](#en-license)

<a id="en-model"></a>
## 1. Download the model

The model (`transkun_v2.onnx`, ~58 MB) is **not stored in the git repository**. Download it from the release page:

👉 **https://github.com/XibeoFlower/Transkun-Rust-Version/releases/tag/2.0**

Put the file in the `models/` folder:

```bash
mkdir -p models
curl -L -o models/transkun_v2.onnx \
  https://github.com/XibeoFlower/Transkun-Rust-Version/releases/download/2.0/transkun_v2.onnx
```

Optional integrity check (Linux/macOS: `sha256sum`, macOS also `shasum -a 256`, Windows: `certutil -hashfile transkun_v2.onnx SHA256`):

```
27e1ff363b3c6270f476f94493178333fdf8549ebe61f3fdcc61587ef37f0f40  transkun_v2.onnx
```

Don't want to download it? You can build it yourself in ~30 s, see [Re-export the model yourself](#en-export).

<a id="en-quick-start"></a>
## 2. Quick start

Requirements: Rust 1.88+ (edition 2024). No other system libraries are needed.

```bash
git clone https://github.com/XibeoFlower/Transkun-Rust-Version
cd Transkun-Rust-Version
# (download the model into models/ first, see above)

cargo build --release
./target/release/transkun -i song.mp3 -o song.mid
```

```
USAGE:
    transkun --input <audio-file> --output <midi-file> [--model <model.onnx>]

OPTIONS:
    -i, --input  <file>    Input audio (wav, mp3, flac, ogg, ...)
    -o, --output <file>    Output MIDI file
    -m, --model  <file>    Model file (default: models/transkun_v2.onnx, or $TRANSKUN_MODEL)
    -q, --quiet            Do not print progress
    -h, --help             Show help
```

Examples:

```bash
transkun -i piano.wav -o piano.mid                       # default model path
transkun -i piano.flac -o out.mid -m /path/to/transkun_v2.onnx
TRANSKUN_MODEL=/data/transkun_v2.onnx transkun -i a.mp3 -o a.mid -q
```

Notes:
- Speed is about real time on a 2-core CPU (33 s of audio ≈ 32 s). More cores are faster.
- The model is built for **solo piano** recordings. Other instruments or mixes will give noisy results.
- Output: one piano track on MIDI channel 0, velocity per note, sustain pedal (CC64) and soft pedal (CC67) events, fixed tempo 120 BPM (timing is in real seconds).

<a id="en-lib"></a>
## 3. Use as a library

```rust
let model = transkun::Transkun::load("models/transkun_v2.onnx")?;
let audio = transkun::audio::load_stereo("song.mp3", transkun::SAMPLE_RATE)?; // [Vec<f32>; 2] @ 44.1 kHz
let events = model.transcribe(&audio)?;     // or transcribe_with_progress(&audio, |done, total| ...)
transkun::events_to_midi(&events).save("song.mid")?;
```

Each `Event` has `start` / `end` (seconds), `velocity` and `event_type()` = `Note(pitch)` or `Pedal(cc)`.

<a id="en-how"></a>
## 4. How it works

Transkun V2 does not predict "is key X pressed in frame t". It predicts **whole intervals** (onset → offset) for each of 90 event types
(88 piano keys + sustain pedal + soft pedal) and picks the best non-overlapping set with a neural semi-CRF. This repo splits the work
between an ONNX neural network (the heavy part) and Rust code (the decoding).

```
 audio file
    │  symphonium: decode + resample to 44.1 kHz, stereo (mono is duplicated)
    ▼
 pad 8 s on both sides, cut into 16 s segments, step 8 s            (Rust)
    │  every segment → frames [1, 2, 691, 4096]  (window 4096, hop 1024, centered, zero padded)
    ▼
 ┌────────────────────────── ONNX network, part 1 ──────────────────────────┐
 │ gain normalisation → STFT with 6 windows (Hann + 5 learnable Gaussians)  │
 │ → power spectrum → mono mean → 229 mel bins (30–8000 Hz) → log           │
 │ → conv + downsample → 6 transformer layers (attention over freq & time)  │
 │ → inner-product scorer                                                   │
 └───────────────┬──────────────────────────────────────────┬───────────────┘
     score [90, 691, 691]                              ctx [90, 691, 256]
   (score of every (end, begin) pair                  (context vector of each frame
    for every event type)                              for every event type)
                 │                                          │
                 ▼                                          │
   semi-CRF Viterbi decoding per event type  (Rust)         │
   → non-overlapping (begin frame, end frame) intervals     │
                 │                                          │
                 └──────────────► gather ctx[begin], ctx[end], ctx[begin]·ctx[end]
                                   → attr [N, 768]  (N = number of intervals)
                                              │
                                              ▼
                              ┌──── ONNX network, part 2 ────┐
                              │ velocity head → [N, 128]     │  argmax → velocity
                              │ refine head   → [N, 4]       │  onset/offset shift
                              └──────────────────────────────┘  + presence flags
                                              │
                                              ▼
   time = (frame + shift) × 1024 / 44100 s                       (Rust)
   merge events across segment borders, trim overlaps,
   drop empty notes → write .mid (midly)
```

Details worth knowing:

1. **Segments.** Audio is processed in 16 s windows with an 8 s hop. A note that crosses a border appears in two segments; the
   `has_onset` / `has_offset` flags (from the presence logits) tell which half is "real", and the pieces are merged.
   Decoding of the next segment is forced to start where the previous one ended (`forced_start_pos`).
2. **Two entry points, one file.** `transkun_v2.onnx` contains two independent sub-graphs. `rten` runs only what is needed for the
   requested outputs: first `frames → score, ctx`, later `attr → velocity, of`. The number of intervals `N` is dynamic.
3. **Sub-frame precision.** The CRF works on 23 ms frames (1024 / 44100). The refine head predicts a continuous shift inside the
   frame (mean of a Continuous-Bernoulli distribution) for both onset and offset, so timing is much finer than the frame grid.
4. **Why decoding is in Rust.** Viterbi needs data-dependent loops and back-tracking, which are awkward to export to ONNX; they are a
   direct port of `viterbiBackward` / `transcribeFrames` / `resolveOverlapping` from the original Python code.

<a id="en-export"></a>
## 5. Re-export the model yourself

Only needed if you do not want to use the release file, or want to export another checkpoint.

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r scripts/requirements-export.txt
python scripts/export_onnx.py                              # → models/transkun_v2.onnx (checks itself against PyTorch)
python scripts/export_onnx.py --weight my.pt --conf my.conf -o out.onnx
```

The script rebuilds the original PyTorch model from the `transkun==2.0.1` pip package, wraps it so the graph has the inputs/outputs
below, replaces the 5-D `scaled_dot_product_attention` (not supported by the ONNX exporter) with an equivalent matmul + softmax, exports
with opset 20, and compares every output with PyTorch through `onnxruntime`.

| input | shape | output | shape |
|---|---|---|---|
| `frames` | `[1, 2, 691, 4096]` | `score` | `[90, 691, 691]` |
|  |  | `ctx` | `[90, 691, 256]` |
| `attr` | `[N, 768]` | `velocity` | `[N, 128]` |
|  |  | `of` | `[N, 4]` |

<a id="en-layout"></a>
## 6. Project layout

```
src/lib.rs                  library API (crate `transkun`)
src/model.rs                load ONNX, segmenting, Viterbi, event merging, MIDI conversion (+ unit tests)
src/audio.rs                decode / resample audio (wav, mp3, flac, ogg, ... via symphonium)
src/midi.rs                 write .mid files (midly)
src/main.rs                 CLI `transkun`
scripts/export_onnx.py      create models/transkun_v2.onnx from the PyTorch checkpoint
scripts/requirements-export.txt
models/                     put transkun_v2.onnx here (not committed)
NOTICE.md                   third-party licenses
```

<a id="en-verify"></a>
## 7. Verification

- ONNX vs PyTorch (onnxruntime): relative error ≤ 5e-5 on all 4 outputs.
- Rust vs original Python Transkun on 30 s of audio: 311/311 notes matched (same pitch and velocity, 6/6 pedal events), timing difference ≤ 1 ms.
- `cargo test` (7 tests) and `cargo clippy` are clean.

<a id="en-license"></a>
## 8. Credits & license

- Transkun by Yujia Yan et al. (MIT): https://github.com/Yujia-Yan/Transkun
  - Y. Yan, Z. Duan, *Scoring intervals using non-hierarchical transformer for automatic piano transcription*, ISMIR 2024 — https://arxiv.org/abs/2404.09466
  - Y. Yan, F. Cwitkowitz, Z. Duan, *Skipping the Frame-Level: Event-Based Piano Transcription With Neural Semi-CRFs*, NeurIPS 2021
- Rust port originally from Neothesia's `neothesia-ai` crate (GPL-3.0): https://github.com/PolyMeilex/Neothesia
- This project: GPL-3.0-or-later (see `LICENSE`). Transkun weights/algorithm: MIT (see `NOTICE.md`).

---

<a id="tiếng-việt"></a>

# 🇻🇳 Tiếng Việt

Chuyển audio piano thành MIDI bằng **Transkun V2** (Y. Yan, Z. Duan), viết hoàn toàn bằng Rust và chạy trên CPU
với [`rten`](https://github.com/robertknight/rten). **Lúc chạy không cần Python hay PyTorch.**

Code Rust được tách từ crate `neothesia-ai` của [Neothesia](https://github.com/PolyMeilex/Neothesia) thành một crate độc lập,
và bổ sung script export model còn thiếu.

## Mục lục

- [Tải model](#vi-model)
- [Bắt đầu nhanh](#vi-quick-start)
- [Dùng như thư viện](#vi-lib)
- [Cách hoạt động](#vi-how)
- [Tự export lại model](#vi-export)
- [Cấu trúc dự án](#vi-layout)
- [Kiểm chứng](#vi-verify)
- [Ghi công & giấy phép](#vi-license)

<a id="vi-model"></a>
## 1. Tải model

Model (`transkun_v2.onnx`, ~58 MB) **không nằm trong repo git**. Hãy tải từ trang release:

👉 **https://github.com/XibeoFlower/Transkun-Rust-Version/releases/tag/2.0**

Đặt file vào thư mục `models/`:

```bash
mkdir -p models
curl -L -o models/transkun_v2.onnx \
  https://github.com/XibeoFlower/Transkun-Rust-Version/releases/download/2.0/transkun_v2.onnx
```

Kiểm tra toàn vẹn (tuỳ chọn; Linux: `sha256sum`, macOS: `shasum -a 256`, Windows: `certutil -hashfile transkun_v2.onnx SHA256`):

```
27e1ff363b3c6270f476f94493178333fdf8549ebe61f3fdcc61587ef37f0f40  transkun_v2.onnx
```

Không muốn tải? Bạn có thể tự tạo model trong khoảng 30 giây, xem [Tự export lại model](#vi-export).

<a id="vi-quick-start"></a>
## 2. Bắt đầu nhanh

Yêu cầu: Rust 1.88+ (edition 2024). Không cần thư viện hệ thống nào khác.

```bash
git clone https://github.com/XibeoFlower/Transkun-Rust-Version
cd Transkun-Rust-Version
# (tải model vào models/ trước, xem mục trên)

cargo build --release
./target/release/transkun -i song.mp3 -o song.mid
```

```
CÁCH DÙNG:
    transkun --input <file-audio> --output <file-midi> [--model <model.onnx>]

TÙY CHỌN:
    -i, --input  <file>    File audio đầu vào (wav, mp3, flac, ogg, ...)
    -o, --output <file>    File MIDI đầu ra
    -m, --model  <file>    File model (mặc định: models/transkun_v2.onnx, hoặc biến $TRANSKUN_MODEL)
    -q, --quiet            Không in tiến độ
    -h, --help             Hiện trợ giúp
```

Ví dụ:

```bash
transkun -i piano.wav -o piano.mid                       # dùng đường dẫn model mặc định
transkun -i piano.flac -o out.mid -m /duong/dan/transkun_v2.onnx
TRANSKUN_MODEL=/data/transkun_v2.onnx transkun -i a.mp3 -o a.mid -q
```

Lưu ý:
- Tốc độ xấp xỉ thời gian thực trên CPU 2 nhân (33 s audio ≈ 32 s). Nhiều nhân sẽ nhanh hơn.
- Model dành cho bản thu **piano solo**. Nhạc cụ khác hoặc bản phối nhiều nhạc cụ sẽ cho kết quả nhiễu.
- Đầu ra: một track piano trên channel 0, có velocity từng nốt, sự kiện pedal sustain (CC64) và soft (CC67), tempo cố định 120 BPM (thời gian tính theo giây thực).

<a id="vi-lib"></a>
## 3. Dùng như thư viện

```rust
let model = transkun::Transkun::load("models/transkun_v2.onnx")?;
let audio = transkun::audio::load_stereo("song.mp3", transkun::SAMPLE_RATE)?; // [Vec<f32>; 2] @ 44.1 kHz
let events = model.transcribe(&audio)?;     // hoặc transcribe_with_progress(&audio, |done, total| ...)
transkun::events_to_midi(&events).save("song.mid")?;
```

Mỗi `Event` có `start` / `end` (giây), `velocity` và `event_type()` là `Note(pitch)` hoặc `Pedal(cc)`.

<a id="vi-how"></a>
## 4. Cách hoạt động

Transkun V2 không dự đoán kiểu "phím X có đang nhấn ở frame t không". Nó dự đoán **cả khoảng** (onset → offset) cho từng loại sự kiện trong 90 loại
(88 phím đàn + pedal sustain + pedal soft), rồi chọn tập khoảng không chồng lấn tốt nhất bằng semi-CRF thần kinh. Repo này chia việc giữa
mạng nơ-ron ONNX (phần nặng) và code Rust (phần giải mã).

```
 file audio
    │  symphonium: giải mã + resample về 44.1 kHz, stereo (mono thì nhân đôi)
    ▼
 đệm 8 s hai đầu, cắt thành các segment 16 s, bước 8 s              (Rust)
    │  mỗi segment → frames [1, 2, 691, 4096]  (cửa sổ 4096, hop 1024, căn giữa, đệm số 0)
    ▼
 ┌─────────────────────────── Mạng ONNX, phần 1 ────────────────────────────┐
 │ chuẩn hoá gain → STFT 6 cửa sổ (Hann + 5 Gaussian học được)              │
 │ → phổ công suất → trung bình thành mono → 229 mel (30–8000 Hz) → log     │
 │ → conv + giảm mẫu → 6 lớp transformer (attention theo tần số & thời gian)│
 │ → bộ chấm điểm tích vô hướng                                             │
 └───────────────┬──────────────────────────────────────────┬───────────────┘
     score [90, 691, 691]                              ctx [90, 691, 256]
   (điểm của mọi cặp (end, begin)                     (vector ngữ cảnh của từng frame
    cho từng loại sự kiện)                             cho từng loại sự kiện)
                 │                                          │
                 ▼                                          │
   giải mã Viterbi semi-CRF cho từng loại sự kiện  (Rust)   │
   → các khoảng (frame đầu, frame cuối) không chồng lấn     │
                 │                                          │
                 └──────────────► lấy ctx[begin], ctx[end], ctx[begin]·ctx[end]
                                   → attr [N, 768]  (N = số khoảng)
                                              │
                                              ▼
                              ┌──── Mạng ONNX, phần 2 ───────┐
                              │ nhánh velocity → [N, 128]    │  argmax → velocity
                              │ nhánh tinh chỉnh → [N, 4]    │  độ lệch onset/offset
                              └──────────────────────────────┘  + cờ "có thật"
                                              │
                                              ▼
   thời gian = (frame + độ lệch) × 1024 / 44100 giây             (Rust)
   ghép sự kiện ở biên segment, cắt phần chồng lấn,
   bỏ nốt rỗng → ghi file .mid (midly)
```

Một số chi tiết đáng biết:

1. **Segment.** Audio được xử lý theo cửa sổ 16 s, bước 8 s. Nốt nằm vắt qua biên sẽ xuất hiện ở hai segment; cờ
   `has_onset` / `has_offset` (suy ra từ presence logits) cho biết nửa nào là "thật" và các mảnh được ghép lại.
   Segment sau được ép bắt đầu giải mã đúng chỗ segment trước kết thúc (`forced_start_pos`).
2. **Hai lối vào, một file.** `transkun_v2.onnx` chứa hai đồ thị con độc lập. `rten` chỉ chạy phần cần cho output được yêu cầu:
   trước là `frames → score, ctx`, sau đó là `attr → velocity, of`. Số khoảng `N` là động.
3. **Độ chính xác dưới mức frame.** CRF làm việc trên frame 23 ms (1024 / 44100). Nhánh tinh chỉnh dự đoán một độ lệch liên tục trong frame
   (trung bình của phân phối Continuous-Bernoulli) cho cả onset và offset, nên thời gian mịn hơn nhiều so với lưới frame.
4. **Vì sao giải mã bằng Rust.** Viterbi cần vòng lặp phụ thuộc dữ liệu và truy vết ngược, khó export sang ONNX; phần này là bản port trực tiếp của
   `viterbiBackward` / `transcribeFrames` / `resolveOverlapping` trong code Python gốc.

<a id="vi-export"></a>
## 5. Tự export lại model

Chỉ cần khi bạn không muốn dùng file ở trang release, hoặc muốn export checkpoint khác.

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r scripts/requirements-export.txt
python scripts/export_onnx.py                              # → models/transkun_v2.onnx (tự so sánh với PyTorch)
python scripts/export_onnx.py --weight my.pt --conf my.conf -o out.onnx
```

Script dựng lại model PyTorch gốc từ gói pip `transkun==2.0.1`, bọc lại để đồ thị có đúng input/output ở bảng dưới, thay
`scaled_dot_product_attention` 5D (exporter ONNX không hỗ trợ) bằng matmul + softmax tương đương, export với opset 20, rồi so sánh từng output
với PyTorch qua `onnxruntime`.

| input | shape | output | shape |
|---|---|---|---|
| `frames` | `[1, 2, 691, 4096]` | `score` | `[90, 691, 691]` |
|  |  | `ctx` | `[90, 691, 256]` |
| `attr` | `[N, 768]` | `velocity` | `[N, 128]` |
|  |  | `of` | `[N, 4]` |

<a id="vi-layout"></a>
## 6. Cấu trúc dự án

```
src/lib.rs                  API thư viện (crate `transkun`)
src/model.rs                nạp ONNX, chia segment, Viterbi, ghép event, tạo MIDI (+ unit test)
src/audio.rs                giải mã / resample audio (wav, mp3, flac, ogg, ... qua symphonium)
src/midi.rs                 ghi file .mid (midly)
src/main.rs                 CLI `transkun`
scripts/export_onnx.py      tạo models/transkun_v2.onnx từ checkpoint PyTorch
scripts/requirements-export.txt
models/                     đặt transkun_v2.onnx vào đây (không commit)
NOTICE.md                   giấy phép bên thứ ba
```

<a id="vi-verify"></a>
## 7. Kiểm chứng

- ONNX so với PyTorch (onnxruntime): sai số tương đối ≤ 5e-5 trên cả 4 output.
- Rust so với Transkun Python gốc trên 30 s audio: 311/311 nốt khớp (cùng pitch và velocity, 6/6 sự kiện pedal), lệch thời gian ≤ 1 ms.
- `cargo test` (7 test) và `cargo clippy` đều sạch.

<a id="vi-license"></a>
## 8. Ghi công & giấy phép

- Transkun của Yujia Yan và cộng sự (MIT): https://github.com/Yujia-Yan/Transkun
  - Y. Yan, Z. Duan, *Scoring intervals using non-hierarchical transformer for automatic piano transcription*, ISMIR 2024 — https://arxiv.org/abs/2404.09466
  - Y. Yan, F. Cwitkowitz, Z. Duan, *Skipping the Frame-Level: Event-Based Piano Transcription With Neural Semi-CRFs*, NeurIPS 2021
- Bản port Rust ban đầu từ crate `neothesia-ai` của Neothesia (GPL-3.0): https://github.com/PolyMeilex/Neothesia
- Dự án này: GPL-3.0-or-later (xem `LICENSE`). Trọng số/thuật toán Transkun: MIT (xem `NOTICE.md`).
