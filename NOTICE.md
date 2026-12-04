# Third-party notices

## Transkun (model architecture, pretrained weights, decoding algorithm)

`models/transkun_v2.onnx` is the pretrained Transkun V2 checkpoint (`transkun==2.0.1`, `pretrained/2.0.pt`)
exported to ONNX by `scripts/export_onnx.py`. `src/model.rs` is a Rust port of the decoding logic of
https://github.com/Yujia-Yan/Transkun (`TransKun.transcribe`, `transcribeFrames`, `viterbiBackward`, ...),
originally extracted from the `neothesia-ai` crate of Neothesia (https://github.com/PolyMeilex/Neothesia, GPL-3.0).

Papers:
- Y. Yan, Z. Duan, "Scoring intervals using non-hierarchical transformer for automatic piano transcription", ISMIR 2024. https://arxiv.org/abs/2404.09466
- Y. Yan, F. Cwitkowitz, Z. Duan, "Skipping the Frame-Level: Event-Based Piano Transcription With Neural Semi-CRFs", NeurIPS 2021.

Transkun license:

MIT License

Copyright (c) 2021 Yujia Yan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
