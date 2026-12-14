import os
import struct
import sys
import zipfile
from pathlib import Path

import h5py

zp = Path(sys.argv[1])
out = Path('/tmp/h5x')
with zipfile.ZipFile(zp) as z:
    for i in z.infolist():
        print(i.filename, 'compressed', i.compress_size, 'size', i.file_size, 'crc', hex(i.CRC))
    print('zip test result', z.testzip())
    z.extractall(out)
for p in out.glob('*.h5'):
    head = p.read_bytes()[:96]
    ver = head[8]
    at = {0: 40, 1: 44}.get(ver, 28)
    eof = struct.unpack('<Q', head[at:at + 8])[0]
    size = p.stat().st_size
    print(p.name, 'file size', size, 'superblock version', ver, 'stored end-of-file', eof, 'missing bytes', eof - size)
    if eof > size:
        os.truncate(p, eof)
    with h5py.File(p, 'r') as f:
        for k in sorted(f.keys()):
            d = f[k]
            if not hasattr(d, 'shape') or d.ndim == 0 or d.shape[0] == 0:
                continue
            n = d.shape[0]
            res = []
            for frac in (0, 0.25, 0.5, 0.75, 0.999):
                i = int(frac * n)
                try:
                    d[i]
                    res.append('ok')
                except Exception as e:
                    res.append('FAIL')
            print(k, d.shape, d.chunks, res)
