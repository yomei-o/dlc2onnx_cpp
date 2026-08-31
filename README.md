# dlc2onnx_cpp

Convert Qualcomm SNPE **`.dlc` containers back to ONNX** — the direction the
Snapdragon Neural Processing SDK does not ship a tool for — and forward again,
in both Python and C++, with no third-party dependencies in either.

```
dlc2onnx  model.dlc  -o model.onnx     # DLC -> ONNX   (no SNPE SDK needed)
onnx2dlc  model.onnx -o model.dlc      # ONNX -> DLC   (no SNPE SDK needed)
dlc_info  model.dlc                    # dump the graph
```

The DLC format is undocumented, so the field layouts here were recovered from
real containers and checked against Netron's reverse engineering. The result is
verified numerically, not just structurally: converting `models/yolov8n.dlc`
back to ONNX reproduces the original `yolov8n.onnx` to **6.7e-07 relative** on
random input, and `onnx -> dlc -> onnx` is **bit exact**.

## Status

| | |
|---|---|
| DLC v4 (SNPE 2.x, FlatBuffers `NETD` + `NETP`/`NR64`) | read, write |
| DLC v3 (SNPE 1.x, FlatBuffers, different op vocabulary) | read |
| DLC v2 (SNPE 1.1x, protobuf encoded) | rejected with a clear message |
| Quantized weights (quint8 / qint8 / qint32, per tensor and per axis) | dequantized to float32 |
| Python and C++ | full parity, cross-checked in the test suite |

## Quick start

```sh
python test/fetch_models.py          # pull the public .dlc test models
python python/dlc2onnx.py models/yolov8n.dlc -o yolov8n.onnx

./build.sh                           # header only, C++17, no libraries
build/dlc2onnx models/yolov8n.dlc -o yolov8n.onnx

python test/run_tests.py models/yolov8n.onnx
```

## What a .dlc actually is

A stored (uncompressed) zip with three members:

```
dlc.metadata   text  key=value lines - including the exact snpe-onnx-to-dlc
                     command line the model was produced with
model          bin   D5 0A <major:u16> <minor:u16> 00 00  +  FlatBuffers 'NETD'
model.params   bin   the same header  +  FlatBuffers 'NETP' or 'NR64'
```

`major` is 2 for a protobuf encoded container, 3 or 4 for FlatBuffers. There is
no published schema, so `python/dlc/schema.py` and `cpp/dlc_flat/dlc_schema.hpp`
carry the vtable slot numbers, and every value that is an enum rather than a
number was pinned against real data rather than guessed — see
**Format notes** below.

## What the conversion can and cannot recover

`snpe-onnx-to-dlc` is lossy in ways nothing can undo:

* **Batch norm is folded into the preceding convolution.** The separate scale
  and shift weights no longer exist. The output is numerically equivalent to the
  original network, not structurally identical to the original file.
* **Activations are normalised into a single `Neuron` op.** A `Sigmoid` and a
  `Relu` are the same op with a different `neuron_type`.
* **Shape arithmetic is constant folded away.** `Shape -> Gather -> Mul -> Slice`
  chains become literal indices.

What does survive is better than it sounds: the original ONNX tensor names are
kept verbatim (`model.0.conv.weight`, `onnx::Mul_129`), so a converted graph
still reads like the model it came from.

### Layout

SNPE keeps activations in **NHWC** and convolution weights in **HWIO**; ONNX
wants **NCHW** and **OIHW**. Rather than rewriting every axis attribute in the
graph, the converter wraps each spatial op in a `Transpose` pair and then folds
the redundant ones away. That is always correct, and once folded the output has
transposes only where the original model genuinely changed layout.

`--nchw-io` exposes an NCHW graph input like the original ONNX had, instead of
the NHWC one the DLC declares.

## Format notes

Things that cost real time to work out, recorded so they do not have to be
worked out again:

* **NR64 weight blobs use a 64 bit vector length.** `Buffer.bytes` carries a
  `uint64` length while the nested `NETP` payload inside the same container
  keeps a `uint32` one. Reading both as 32 bit shifts every weight tensor by
  four bytes, which looks like plausible-but-wrong weights rather than an error.
* **NR64 binds weights positionally.** Static graph tensors first, *sorted by
  name*, then every tensor valued node attribute in node order.
* **The quantisation encoding is (bitwidth, min, max, scale, offset)** — not
  (axis, scale, min, max, offset). Confirmed on `models/sample.dlc`, where
  `(0 + offset) * scale` reproduces the stored `min` and `(255 + offset) * scale`
  the stored `max`. So the dequantise formula is `real = (q + offset) * scale`.
* **Quantized element width comes from the type name, not the encoding.** A per
  axis encoding leaves its `bitwidth` field at 8 even for a `qint32` bias.
* **Data types spell their width in hex digits.** `0x0232` is float**32**,
  `0x0064` is int**64**; the low byte reads as decimal digits, not as a number.
* **`location` is not a reliable input marker.** SNPE 2.15 marks activations 3
  and only the real input 0; SNPE 2.5 marks nearly everything 0. Graph inputs
  are found structurally instead: consumed, never produced, and carrying no data.
* **v3 is a different dialect.** `Convolutional` with scalar `stride`/`stride_y`
  attributes instead of `Conv2d` with a stride tensor, integer activation enums
  instead of a `neuron_type` string, float weights in a *float* vector instead
  of a byte one, and weight names (`weights_0`, `bias`) that are only unique
  within their node. It is normalised into the v4 vocabulary at read time so the
  ONNX converter only ever sees one dialect. The enum values were pinned by
  cross reading the v3 and v4 builds of the same yolov8n
  (`models/yolov8n_op11_v1.dlc` against `models/yolov8n.dlc`); unknown values
  raise rather than guess.

## Layout of the repo

```
python/
  dlc2onnx.py  onnx2dlc.py  dlc_info.py     command line entry points
  dlc/flatbuf.py  fbwrite.py                FlatBuffers reader and writer
  dlc/schema.py                             the reverse engineered field offsets
  dlc/model.py  dlc_write.py                container read and write
  dlc/v3norm.py                             SNPE 1.x -> 2.x vocabulary
  dlc/shape.py                              shape inference over the DLC IR
  dlc/onnx_proto.py  onnx_read.py           ONNX protobuf writer and reader
  dlc/convert.py                            DLC -> ONNX
  dlc/to_dlc.py                             ONNX -> DLC
cpp/
  dlc_flat/*.hpp                            the same, header only, C++17
  dlc2onnx.cpp  onnx2dlc.cpp  dlc_info.cpp
test/
  fetch_models.py                           download the public .dlc fixtures
  run_tests.py                              regression suite
```

The C++ side is header only and standard library only; `build.sh` is three
independent compiles. Includes are by filename, with the directory passed via
`-I`.

## Tests

`python test/run_tests.py models/yolov8n.onnx` runs, for every fetched model:

* **dlc2onnx** — converts, passes `onnx.checker`, and runs under onnxruntime.
* **rewrite** — read the container, write it back, read again; every node,
  attribute and weight byte must be identical.
* **roundtrip** — `onnx -> dlc -> onnx` must be numerically identical to the
  original (currently max abs diff 0).
* **cpp dlc2onnx** — the C++ output must compute exactly what the Python output
  computes.
* **cpp onnx2dlc** — the C++ container must be the same graph the Python one
  writes.

Models that have not been fetched are skipped, and the numeric tests are skipped
when onnx/onnxruntime are not installed, so a bare checkout still gives a signal.

## Limitations

* **DLC v2** (SNPE 1.1x) is protobuf encoded rather than FlatBuffers and is not
  supported yet. `models/mobilenet-SSD.dlc` is one; it is rejected with a message
  saying so rather than misread.
* **Deflated zip members** are rejected. Every container SNPE writes is stored,
  but a repacked one might not be.
* `onnx2dlc` writes a container this project's own reader round trips exactly,
  and which follows the layout SNPE's converter produces. It has **not** been
  run on a Snapdragon device — there is no SNPE runtime here to try it against.
* Quantized models are dequantized to float32 by default. `--keep-quant` leaves
  the fixed point weights in place, but no QDQ nodes are emitted around them yet.

## License

BSD 3-Clause. The DLC field layouts were cross-checked against
[Netron](https://github.com/lutzroeder/netron)'s `dlc.js` (MIT). The test models
are Netron's public regression fixtures and belong to their respective authors.
