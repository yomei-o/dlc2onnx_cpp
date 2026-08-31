"""Convert a Qualcomm SNPE .dlc container back into an ONNX model."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dlc import convert as dlcconvert
from dlc import model as dlcmodel


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='convert a Qualcomm SNPE .dlc back to ONNX')
    ap.add_argument('dlc')
    ap.add_argument('-o', '--output', help='output .onnx (default: alongside)')
    ap.add_argument('--opset', type=int, default=13)
    ap.add_argument('--graph', type=int, default=0,
                    help='index of the graph to convert')
    ap.add_argument('--keep-quant', action='store_true',
                    help='keep quantized weights instead of dequantizing')
    ap.add_argument('--nchw-io', action='store_true',
                    help='expose an NCHW input like the original ONNX model')
    ap.add_argument('--no-fold', action='store_true',
                    help='keep every layout Transpose the converter inserts')
    ap.add_argument('-q', '--quiet', action='store_true')
    args = ap.parse_args(argv)

    out = args.output or os.path.splitext(args.dlc)[0] + '.onnx'

    model = dlcmodel.load(args.dlc)
    data, report = dlcconvert.convert(
        model,
        graph_index=args.graph,
        opset=args.opset,
        dequantize=not args.keep_quant,
        nchw_io=args.nchw_io,
        fold=not args.no_fold)

    with open(out, 'wb') as f:
        f.write(data)

    if not args.quiet:
        print('%s  (dlc v%d.%d, %s %s)'
              % (args.dlc, model.version[0], model.version[1],
                 model.source, model.converter_version))
        print('  %d DLC nodes -> %d ONNX nodes, %d initializers'
              % (report['nodes_in'], report['nodes_out'],
                 report['initializers']))
        print('  inputs  : %s' % ', '.join(report['inputs']))
        print('  outputs : %s' % ', '.join(report['outputs']))
        for w in report['warnings']:
            print('  warning : %s' % w)
        print('  wrote %s (%d bytes)' % (out, len(data)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
