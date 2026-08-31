"""Regression tests for both converters.

Run `python test/fetch_models.py` first to populate models/.  Tests over models
that are not present are skipped rather than failed, so a partial checkout still
gives a useful signal.

onnx / onnxruntime are optional: without them the structural tests still run and
the numeric ones are skipped.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'python'))

from dlc import convert as dlcconvert          # noqa: E402
from dlc import dlc_write                      # noqa: E402
from dlc import model as dlcmodel              # noqa: E402
from dlc import onnx_read                      # noqa: E402
from dlc import to_dlc                         # noqa: E402

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
except ImportError:
    np = onnx = ort = None

MODELS = os.path.join(ROOT, 'models')

PASS, FAIL, SKIP = [], [], []


def report(name, ok, detail=''):
    if ok is None:
        SKIP.append(name)
        print('SKIP %-46s %s' % (name, detail))
    elif ok:
        PASS.append(name)
        print('ok   %-46s %s' % (name, detail))
    else:
        FAIL.append(name)
        print('FAIL %-46s %s' % (name, detail))


def model_path(name):
    p = os.path.join(MODELS, name)
    return p if os.path.exists(p) else None


def check_onnx(blob, feed_shape=None):
    """Returns (checker ok, session or error string)."""
    if onnx is None:
        return None, 'onnx not installed'
    with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
        f.write(blob)
        path = f.name
    try:
        onnx.checker.check_model(onnx.load(path))
        session = ort.InferenceSession(path,
                                       providers=['CPUExecutionProvider'])
        return True, session
    except Exception as exc:                    # noqa: BLE001
        return False, str(exc)[:200]
    finally:
        os.unlink(path)


def run_session(session):
    feed = {}
    for i in session.get_inputs():
        dims = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
        feed[i.name] = np.random.default_rng(0).random(
            dims, dtype=np.float32)
    return session.run(None, feed)


def test_dlc_to_onnx(name):
    path = model_path(name)
    if path is None:
        return report('dlc2onnx %s' % name, None, 'model not fetched')
    try:
        m = dlcmodel.load(path)
        blob, rep = dlcconvert.convert(m)
    except Exception as exc:                    # noqa: BLE001
        return report('dlc2onnx %s' % name, False, repr(exc)[:180])
    ok, session = check_onnx(blob)
    if ok is None:
        return report('dlc2onnx %s' % name, True,
                      'converted, %d nodes (no onnx installed)'
                      % rep['nodes_out'])
    if not ok:
        return report('dlc2onnx %s' % name, False, session)
    try:
        outs = run_session(session)
    except Exception as exc:                    # noqa: BLE001
        return report('dlc2onnx %s' % name, False, 'run: %s' % repr(exc)[:150])
    report('dlc2onnx %s' % name, True,
           'v%d.%d, %d -> %d nodes, out %s'
           % (m.version[0], m.version[1], rep['nodes_in'], rep['nodes_out'],
              [tuple(o.shape) for o in outs]))


def test_dlc_rewrite(name):
    """Read a real container, write it back, read again: nothing may change."""
    path = model_path(name)
    if path is None:
        return report('rewrite %s' % name, None, 'model not fetched')
    try:
        a = dlcmodel.load(path)
        b = dlcmodel.load(dlc_write.dumps(a))
    except Exception as exc:                    # noqa: BLE001
        return report('rewrite %s' % name, False, repr(exc)[:180])
    ga, gb = a.graphs[0], b.graphs[0]
    if len(ga.nodes) != len(gb.nodes) or len(ga.tensors) != len(gb.tensors):
        return report('rewrite %s' % name, False,
                      'node/tensor count changed')
    for na, nb in zip(ga.nodes, gb.nodes):
        if (na.name, na.type, na.inputs, na.outputs) != \
                (nb.name, nb.type, nb.inputs, nb.outputs):
            return report('rewrite %s' % name, False,
                          'node %r changed' % na.name)
        for key in na.attrs:
            va, vb = na.attrs[key], nb.attrs.get(key)
            if vb is None:
                return report('rewrite %s' % name, False,
                              'attribute %r lost on %r' % (key, na.name))
            if isinstance(va.value, dlcmodel.Tensor):
                if na.ints(key) != nb.ints(key):
                    return report('rewrite %s' % name, False,
                                  'attribute %r changed on %r'
                                  % (key, na.name))
            elif va.value != vb.value:
                return report('rewrite %s' % name, False,
                              'attribute %r changed on %r' % (key, na.name))
    for key, ta in ga.tensors.items():
        tb = gb.tensors.get(key)
        if tb is None or (ta.shape, ta.dtype, ta.data) != \
                (tb.shape, tb.dtype, tb.data):
            return report('rewrite %s' % name, False,
                          'tensor %r changed' % key)
    report('rewrite %s' % name, True,
           '%d nodes, %d tensors identical' % (len(ga.nodes),
                                               len(ga.tensors)))


def test_round_trip(onnx_path):
    """onnx -> dlc -> onnx has to be numerically identical."""
    if ort is None:
        return report('roundtrip %s' % os.path.basename(onnx_path), None,
                      'onnxruntime not installed')
    if not os.path.exists(onnx_path):
        return report('roundtrip %s' % os.path.basename(onnx_path), None,
                      'reference model not built')
    name = os.path.basename(onnx_path)
    try:
        src = onnx_read.load(onnx_path)
        dlc_model, _ = to_dlc.convert(src)
        blob = dlc_write.dumps(dlc_model)
        back, _ = dlcconvert.convert(dlcmodel.load(blob))
    except Exception as exc:                    # noqa: BLE001
        return report('roundtrip %s' % name, False, repr(exc)[:180])
    ok, session = check_onnx(back)
    if not ok:
        return report('roundtrip %s' % name, False, session)
    ref = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    dims = [d if isinstance(d, int) and d > 0 else 1
            for d in ref.get_inputs()[0].shape]
    x = np.random.default_rng(7).random(dims, dtype=np.float32)
    a = ref.run(None, {ref.get_inputs()[0].name: x})[0]
    b = session.run(None, {session.get_inputs()[0].name: x})[0]
    diff = float(np.abs(a - b).max())
    report('roundtrip %s' % name, diff == 0.0, 'max abs diff %g' % diff)


def _exe(name):
    for candidate in (os.path.join(ROOT, 'build', name + '.exe'),
                      os.path.join(ROOT, 'build', name)):
        if os.path.exists(candidate):
            return candidate
    return None


def test_cpp_dlc_to_onnx(name):
    """The C++ port must produce an ONNX that computes what Python's does."""
    exe = _exe('dlc2onnx')
    path = model_path(name)
    if exe is None or path is None:
        return report('cpp dlc2onnx %s' % name, None,
                      'binary not built' if exe is None else 'model not fetched')
    if ort is None:
        return report('cpp dlc2onnx %s' % name, None, 'onnxruntime not installed')
    out = os.path.join(tempfile.gettempdir(), 'cpp_' + name + '.onnx')
    proc = subprocess.run([exe, path, '-o', out, '-q'],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return report('cpp dlc2onnx %s' % name, False,
                      proc.stderr.strip()[:180])
    try:
        blob, _ = dlcconvert.convert(dlcmodel.load(path))
        ok, py_session = check_onnx(blob)
        if not ok:
            return report('cpp dlc2onnx %s' % name, False, py_session)
        cpp_session = ort.InferenceSession(out,
                                           providers=['CPUExecutionProvider'])
        rng = np.random.default_rng(3)
        feed = {}
        for i in py_session.get_inputs():
            dims = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
            feed[i.name] = rng.random(dims, dtype=np.float32)
        a = py_session.run(None, feed)
        b = cpp_session.run(None, {i.name: feed[i.name]
                                   for i in cpp_session.get_inputs()})
        diff = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
    except Exception as exc:                    # noqa: BLE001
        return report('cpp dlc2onnx %s' % name, False, repr(exc)[:180])
    report('cpp dlc2onnx %s' % name, diff == 0.0,
           'python vs c++ max abs diff %g' % diff)


def test_cpp_onnx_to_dlc(onnx_path):
    """The C++ onnx2dlc must write the same graph the Python one writes."""
    exe = _exe('onnx2dlc')
    name = os.path.basename(onnx_path)
    if exe is None or not os.path.exists(onnx_path):
        return report('cpp onnx2dlc %s' % name, None,
                      'binary not built' if exe is None
                      else 'reference model not built')
    out = os.path.join(tempfile.gettempdir(), 'cpp_' + name + '.dlc')
    proc = subprocess.run([exe, onnx_path, '-o', out, '-q'],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return report('cpp onnx2dlc %s' % name, False,
                      proc.stderr.strip()[:180])
    try:
        src = onnx_read.load(onnx_path)
        py_model, _ = to_dlc.convert(src)
        a = py_model.graphs[0]
        b = dlcmodel.load(out).graphs[0]
    except Exception as exc:                    # noqa: BLE001
        return report('cpp onnx2dlc %s' % name, False, repr(exc)[:180])
    if len(a.nodes) != len(b.nodes) or len(a.tensors) != len(b.tensors):
        return report('cpp onnx2dlc %s' % name, False,
                      'node/tensor count differs (%d/%d vs %d/%d)'
                      % (len(a.nodes), len(a.tensors), len(b.nodes),
                         len(b.tensors)))
    for na, nb in zip(a.nodes, b.nodes):
        if (na.name, na.type, na.inputs, na.outputs) !=                 (nb.name, nb.type, nb.inputs, nb.outputs):
            return report('cpp onnx2dlc %s' % name, False,
                          'node %r differs' % na.name)
        for key in na.attrs:
            va = na.attrs[key].value
            vb = nb.attrs[key].value if key in nb.attrs else None
            if isinstance(va, dlcmodel.Tensor):
                if na.ints(key) != nb.ints(key):
                    return report('cpp onnx2dlc %s' % name, False,
                                  'attribute %r differs on %r' % (key, na.name))
            elif va != vb:
                return report('cpp onnx2dlc %s' % name, False,
                              'attribute %r differs on %r' % (key, na.name))
    for key, ta in a.tensors.items():
        tb = b.tensors.get(key)
        if tb is None or (ta.shape, ta.dtype, ta.data) !=                 (tb.shape, tb.dtype, tb.data):
            return report('cpp onnx2dlc %s' % name, False,
                          'tensor %r differs' % key)
    report('cpp onnx2dlc %s' % name, True,
           '%d nodes, %d tensors identical to the Python port'
           % (len(a.nodes), len(a.tensors)))


def main():
    names = ['yolov8n.dlc', 'yolov8n_op11_v1.dlc', 'yolov8n_op11_v2.dlc',
             'sample.dlc', 'inception_v3_quantized.dlc']
    for name in names:
        test_dlc_to_onnx(name)
    print()
    for name in names:
        test_dlc_rewrite(name)
    print()
    for path in sys.argv[1:]:
        test_round_trip(path)
    print()
    for name in names:
        test_cpp_dlc_to_onnx(name)
    print()
    for path in sys.argv[1:]:
        test_cpp_onnx_to_dlc(path)

    print('\n%d passed, %d failed, %d skipped' % (len(PASS), len(FAIL),
                                                  len(SKIP)))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
