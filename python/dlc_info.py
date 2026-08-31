"""Dump the contents of a .dlc container."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dlc import model as dlcmodel


def main():
    ap = argparse.ArgumentParser(description='inspect a Qualcomm SNPE .dlc')
    ap.add_argument('dlc')
    ap.add_argument('-n', '--nodes', type=int, default=0,
                    help='print the first N nodes in full')
    ap.add_argument('-t', '--tensors', type=int, default=0,
                    help='print the first N tensors in full')
    args = ap.parse_args()

    m = dlcmodel.load(args.dlc)
    print('dlc version : %d.%d' % m.version)
    print('converter   : %s %s' % (m.source, m.converter_version))
    for g in m.graphs:
        types = {}
        for n in g.nodes:
            types[n.type] = types.get(n.type, 0) + 1
        static = [t for t in g.tensors.values() if t.is_static]
        withdata = [t for t in static if t.data]
        print('graph "%s": %d nodes, %d tensors '
              '(%d static, %d with data), %d op types'
              % (g.name, len(g.nodes), len(g.tensors), len(static),
                 len(withdata), len(types)))
        for t in g.inputs:
            print('  input  %s %s%s' % (t.name, t.dtype, t.shape))
        for name, c in sorted(types.items(), key=lambda kv: -kv[1]):
            print('   %5d  %s' % (c, name))
        for n in g.nodes[:args.nodes]:
            print('  %-24s %s' % (n.type, n.name))
            print('     in  %s' % (n.inputs,))
            print('     out %s' % (n.outputs,))
            for a in n.attrs.values():
                print('     .%s' % (a,))
        for t in list(g.tensors.values())[:args.tensors]:
            print('  %r %s' % (t, t.quant or ''))


if __name__ == '__main__':
    main()
