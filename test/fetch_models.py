"""Download the public .dlc files the tests run against.

They are Netron's regression fixtures; none of them ship with this repo so the
checkout stays small.
"""
import io
import os
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(os.path.dirname(HERE), 'models')

MODELS = {
    'yolov8n.dlc':
        'https://github.com/lutzroeder/netron/files/13344121/yolov8n.dlc.zip',
    'yolov8n_op11_v1.dlc':
        'https://github.com/lutzroeder/netron/files/10527011/yolov8n_op11_v1.dlc.zip',
    'yolov8n_op11_v2.dlc':
        'https://github.com/lutzroeder/netron/files/10527012/yolov8n_op11_v2.dlc.zip',
    'mobilenet-SSD.dlc':
        'https://github.com/lutzroeder/netron/files/10528507/mobilenet-SSD.dlc.zip',
    'inception_v3_quantized.dlc':
        'https://github.com/lutzroeder/netron/files/5615377/inception_v3_quantized.dlc.zip',
    'sample.dlc':
        'https://github.com/lutzroeder/netron/files/12207883/sample.dlc.zip',
    'model_front_mibokeh_video.dlc':
        'https://github.com/lutzroeder/netron/files/8767521/model_front_mibokeh_video.dlc.zip',
    'dmonitoring_model_q.dlc':
        'https://github.com/lutzroeder/netron/files/8767255/dmonitoring_model_q.dlc.zip',
}


def main():
    os.makedirs(DEST, exist_ok=True)
    wanted = sys.argv[1:] or sorted(MODELS)
    for name in wanted:
        out = os.path.join(DEST, name)
        if os.path.exists(out):
            print('have %s' % name)
            continue
        url = MODELS[name]
        print('fetching %s' % name)
        with urllib.request.urlopen(url) as r:
            blob = r.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            member = [n for n in z.namelist() if n.endswith('.dlc')][0]
            with open(out, 'wb') as f:
                f.write(z.read(member))
        print('  -> %s (%d bytes)' % (out, os.path.getsize(out)))


if __name__ == '__main__':
    main()
