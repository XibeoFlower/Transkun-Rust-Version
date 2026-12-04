# transkun-rs

Chuyển audio piano thành MIDI bằng **Transkun V2** (Y. Yan, Z. Duan) hoàn toàn bằng Rust, chạy trên CPU
với [`rten`](https://github.com/robertknight/rten). Không cần Python/PyTorch lúc chạy.

Code Rust được tách từ crate `neothesia-ai` của Neothesia và bổ sung phần còn thiếu để dùng độc lập
(xem mục "Đã bổ sung gì" bên dưới).

## Ghép model (quan trọng)

Gói zip này không chứa sẵn `models/transkun_v2.onnx` (57.7 MB, vượt giới hạn upload). Model được gửi kèm thành 2 phần,
đặt chúng vào thư mục `models/` rồi ghép lại:

```bash
cd models
cat transkun_v2.onnx.part1 transkun_v2.onnx.part2 > transkun_v2.onnx
sha256sum -c transkun_v2.onnx.sha256        # phải báo OK
```

Hoặc tạo lại trong ~30 giây bằng `scripts/export_onnx.py` (xem mục "Tạo lại model ONNX").

## Cấu trúc

```
models/transkun_v2.onnx     model đã export (~58 MB, trọng số Transkun 2.0.1), ghép từ 2 phần ở trên
src/lib.rs                  API thư viện (crate `transkun`)
src/model.rs                nạp ONNX, chia segment, Viterbi decode, ghép event, tạo MIDI
src/audio.rs                giải mã + resample audio (wav/mp3/flac/ogg... qua symphonium)
src/midi.rs                 ghi file .mid (midly)
src/main.rs                 CLI `transkun`
scripts/export_onnx.py      tạo lại models/transkun_v2.onnx từ checkpoint PyTorch
scripts/requirements-export.txt
```

## Dùng CLI

```bash
cargo build --release
./target/release/transkun -i song.mp3 -o song.mid                 # dùng models/transkun_v2.onnx
./target/release/transkun -i song.wav -o song.mid -m path/to/transkun_v2.onnx -q
```

Model mặc định là `models/transkun_v2.onnx` (tính theo thư mục hiện tại), hoặc đặt biến môi trường `TRANSKUN_MODEL`.
Audio dài được xử lý theo từng segment 16 s (bước 8 s). Tốc độ đo được: 33 s audio ≈ 32 s trên CPU 2 nhân (khoảng 1x realtime), nhiều nhân sẽ nhanh hơn.

## Dùng như thư viện

```rust
let model = transkun::Transkun::load("models/transkun_v2.onnx")?;
let audio = transkun::audio::load_stereo("song.mp3", transkun::SAMPLE_RATE)?; // [Vec<f32>; 2], 44.1 kHz
let events = model.transcribe(&audio)?;          // hoặc transcribe_with_progress(&audio, |done, total| ..)
transkun::events_to_midi(&events).save("song.mid")?;
```

`Event` chứa `start`/`end` (giây), `velocity` và `event_type()` là `Note(pitch)` hoặc `Pedal(cc)` (CC64 sustain, CC67 soft).

## Tạo lại model ONNX

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r scripts/requirements-export.txt
python scripts/export_onnx.py            # -> models/transkun_v2.onnx, tự so sánh với PyTorch bằng onnxruntime
```

Có thể truyền `--weight x.pt --conf x.conf` để export checkpoint khác cùng kiến trúc.

Đồ thị ONNX có 2 "lối vào" độc lập (Rust gọi lần lượt):

| input | shape | output | shape |
|---|---|---|---|
| `frames` | `[1, 2, 691, 4096]` | `score` | `[90, 691, 691]` |
| | | `ctx` | `[90, 691, 256]` |
| `attr` | `[N, 768]` | `velocity` | `[N, 128]` |
| | | `of` | `[N, 4]` |

Phần STFT/mel/backbone/scorer nằm trong đồ thị; Viterbi (semi-CRF) chạy bằng Rust.

## Đã bổ sung gì so với `neothesia-ai` trong zip

- Tách thành crate độc lập (`Cargo.toml` riêng, version dependency cố định, không cần workspace Neothesia), có lib + CLI.
- **`scripts/export_onnx.py`**: trong zip không có model (`*.onnx` bị `.gitignore`) và cũng không có cách tạo ra nó.
  Script này dựng wrapper đúng tên node mà `model.rs` cần (`frames/score/ctx/attr/velocity/of`), thay
  `scaled_dot_product_attention` 5D (exporter không hỗ trợ) bằng matmul+softmax tương đương, rồi tự kiểm tra.
- **`models/transkun_v2.onnx`** đã export sẵn từ checkpoint chính thức (gửi kèm dạng 2 phần).
- Bỏ backend HRPT và dependency `ndarray`/`symphonia` không cần cho Transkun.
- CLI: `--help` thoát đúng, báo lỗi rõ khi thiếu model, `-q`, nhận `$TRANSKUN_MODEL`; thôi in từng note ra stdout.
- API thư viện (`Transkun`, `events_to_midi`, callback tiến độ) và 7 unit test (Viterbi, ghép event, frame, MIDI).

## Kiểm chứng

- ONNX vs PyTorch (onnxruntime): sai số tương đối ≤ 5e-5 trên cả 4 output.
- Rust vs Transkun Python gốc trên 30 s audio: 311/311 note khớp (cùng pitch, velocity, 6/6 pedal event), lệch thời gian ≤ 1 ms.
- `cargo test`, `cargo clippy` sạch.

## License

GPL-3.0-or-later (kế thừa từ Neothesia). Trọng số/thuật toán Transkun theo MIT, xem `NOTICE.md`.
