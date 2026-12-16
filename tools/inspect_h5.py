import os
import struct
import sys
import zipfile
from pathlib import Path

import h5py

zp = Path(sys.argv[1])
out = Path('/tmp/h5x')
with zipfile.ZipFile(zp) as z:
    z.extractall(out)
for p in out.glob('*.h5'):
    size = p.stat().st_size
    with open(p, 'rb') as f:
        head = f.read(96)
        eof = struct.unpack('<Q', head[40:48])[0]
        oh, ct = struct.unpack('<QI', head[64:76])
        bt, heap = struct.unpack('<QQ', head[80:96])
        print('size', size, 'stored eof', eof, 'missing', eof - size)
        print('root object header', oh, 'cache type', ct, 'btree', bt, 'local heap', heap)
        for name, a in (('object header', oh), ('btree', bt), ('local heap', heap)):
            print(name, 'address', a, 'inside file' if a + 32 <= size else 'beyond real end', 'distance from end', size - a)
        for name, a in (('object header', oh), ('btree', bt), ('local heap', heap)):
            if a + 32 <= size:
                f.seek(a)
                print(name, f.read(32))
        f.seek(size - 64)
        print('last 64 bytes', f.read(64))
    os.truncate(p, eof)
    try:
        with h5py.File(p, 'r') as h:
            print('keys', list(h.keys()))
    except Exception as e:
        print('open after padding failed', repr(e)[:200])
