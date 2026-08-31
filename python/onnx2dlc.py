"""Convert an ONNX model into a Qualcomm SNPE .dlc container."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dlc import dlc_write
from dlc import onnx_read
from dlc import to_dlc


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='convert an ONNX model to a Qualcomm SNPE .dlc')
    ap.add_argument('onnx')
    ap.add_argument('-o', '--output', help='output .dlc (default: alongside)')
    ap.add_argument('-q', '--quiet', action='store_true')
    args = ap.parse_args(argv)

    out = args.output or os.path.splitext(args.onnx)[0] + '.dlc'

    model = onnx_read.load(args.onnx)
    dlc_model, report = to_dlc.convert(model)
    size = dlc_write.save(dlc_model, out)

    if not args.quiet:
        g = dlc_model.graphs[0]
        print('%s  (opset %d, producer %s)'
              % (args.onnx, model.opset, model.producer or '?'))
        print('  %d ONNX nodes -> %d DLC nodes, %d tensors, %d constants folded'
              % (report['nodes_in'], report['nodes_out'], report['tensors'],
                 report['folded_constants']))
        print('  inputs  : %s' % ', '.join(t.name for t in g.inputs))
        for w in report['warnings']:
            print('  warning : %s' % w)
        print('  wrote %s (%d bytes)' % (out, size))
    return 0


if __name__ == '__main__':
    sys.exit(main())
