# RESUME

Where the work stands and what to pick up next.

## Done

Both directions work, in Python and C++, with no dependencies:

* `dlc2onnx` reads DLC v3 and v4, dequantizes fixed point weights, and writes
  ONNX. Verified against the original model: `models/yolov8n.dlc` reproduces
  `yolov8n.onnx` to 6.7e-07 relative.
* `onnx2dlc` writes DLC v4 (stored zip, `NETD` + `NETP`). `onnx -> dlc -> onnx`
  is bit exact.
* The C++ port produces the same ONNX and the same DLC graph as the Python one;
  the test suite checks that rather than assuming it.
* `test/run_tests.py models/yolov8n.onnx` — 17 passed, 0 failed.

## Next, roughly in order of value

1. **DLC v2 (SNPE 1.1x).** `models/mobilenet-SSD.dlc` is one. The payload is
   protobuf, not FlatBuffers — its `model` member starts
   `0a 21 0a 12 50 72 65 70` right after the 8 byte header, which is field 1,
   length delimited, containing a nested message whose first field is the string
   "Prep...". Protobuf is self describing on the wire, so this is more tractable
   than v3 was; Netron does not support it at all. The op vocabulary should be
   close to v3's, so `v3norm` is most of the mapping.

2. **Quantized output.** `--keep-quant` keeps fixed point weights but emits no
   QuantizeLinear/DequantizeLinear around them, so the graph is not runnable.
   Emitting proper QDQ from the encodings already parsed would make quantized
   DLCs convert to quantized ONNX instead of float ONNX.

3. **Writing a quantized DLC.** `onnx2dlc` currently writes float32 only. The
   encoding writer in `dlc_write` is already there and round trips, so this is
   mostly a matter of quantizing weights and filling in activation encodings.

4. **Verify on real hardware.** Nothing here has been run through the SNPE
   runtime — there is no Snapdragon device or SDK on this machine. Loading an
   `onnx2dlc` container with `snpe-net-run` on a device is the one check the
   test suite cannot stand in for.

5. **Deflated zip members.** Rejected today. Every container SNPE writes is
   stored, so this only matters for repacked files. Needs an inflate in
   `cpp/dlc_flat/zip_store.hpp`; Python gets it free from `zipfile`.

6. **More ops.** The tables in `convert.py` / `dlc_to_onnx.hpp` cover what the
   five test models use. Unknown ops raise with the op name and its attribute
   list, which is usually enough to add the mapping in one edit on each side.

## Working notes

* Adding an op means editing four places to keep parity: `python/dlc/convert.py`
  and `cpp/dlc_flat/dlc_to_onnx.hpp` for DLC -> ONNX, `python/dlc/to_dlc.py` and
  `cpp/dlc_flat/onnx_to_dlc.hpp` for the reverse, plus a shape rule in
  `python/dlc/shape.py` and `cpp/dlc_flat/dlc_shape.hpp` if the shape is not
  simply the input's.
* Two traps that cost time and would cost it again:
  - In C++, `q = sign ? v : static_cast<uint32_t>(v)` gives both arms the common
    type `uint32_t`, silently dropping the sign.
  - Function argument evaluation is unsequenced in C++, so two `fresh()` calls
    in one call expression generate names in a compiler-dependent order and
    diverge from the Python port. Hoist them.
* An empty shape vector means "unknown" in some places and "rank 0 scalar" in
  others; the C++ side keeps them apart with `OptShape`, matching Python's
  `None` versus `[]`. Conflating them makes `Div(x, 2.0)` poison every shape
  downstream.
