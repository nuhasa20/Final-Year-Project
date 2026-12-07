"""Download one N-CMAPSS .h5 file. 1) NASA S3 zip, 2) fallback: public Google Drive mirror listed in the N-CMAPSS_DL README."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

H5 = os.environ.get('NC_H5', 'N-CMAPSS_DS02-006.h5')
URL = os.environ.get('NC_URL', 'https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip')
FOLDER = os.environ.get('NC_GDRIVE_FOLDER', '1HtnDBGhMoAe53hl3t1XeCO9Z8IKd3-Q-')
OUT = Path('data/ncmapss')
OUT.mkdir(parents=True, exist_ok=True)


def note(t, m, lvl='notice'):
    print(f'::{lvl} title={t}::{str(m)[:400]}'.replace('\n', ' '), flush=True)


def from_nasa():
    r = subprocess.run(['curl', '-L', '-sS', '--retry', '3', '-o', '/tmp/data.bin', '-w', '%{http_code}', URL], capture_output=True, text=True)
    code = r.stdout.strip()
    note('NASA', f'http={code}')
    if code != '200':
        return False
    if zipfile.is_zipfile('/tmp/data.bin'):
        z = zipfile.ZipFile('/tmp/data.bin')
        names = [n for n in z.namelist() if n.endswith(H5)]
        note('zip', f'{len(z.namelist())} files; match={names}')
        if not names:
            return False
        with z.open(names[0]) as src, open(OUT / H5, 'wb') as dst:
            while chunk := src.read(1 << 24):
                dst.write(chunk)
    else:
        os.replace('/tmp/data.bin', OUT / H5)
    return True


def from_gdrive():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
    import gdown
    files = gdown.download_folder(id=FOLDER, skip_download=True, quiet=True, use_cookies=False)
    cand = [f for f in files if any(k in f.path.lower() for k in ('n-cmapss', '17.', 'data set 2', 'data set-2'))]
    note('gdrive-candidates', [f.path for f in cand])
    hit = [f for f in cand if f.path.endswith(H5)] or [f for f in cand if f.path.lower().endswith('.zip')]
    if not hit:
        return False
    dest = OUT / Path(hit[0].path).name
    gdown.download(id=hit[0].id, output=str(dest), quiet=True)
    note('gdrive-download', f'{dest} size={dest.stat().st_size if dest.exists() else None}')
    if dest.suffix == '.zip' and zipfile.is_zipfile(dest):
        z = zipfile.ZipFile(dest)
        names = [n for n in z.namelist() if n.endswith(H5)]
        note('zip', f'{len(z.namelist())} files; match={names}')
        if not names:
            return False
        with z.open(names[0]) as src, open(OUT / H5, 'wb') as dst:
            while chunk := src.read(1 << 24):
                dst.write(chunk)
        dest.unlink()
    return (OUT / H5).exists() and (OUT / H5).stat().st_size > 1e6


ok = False
for fn in (from_nasa, from_gdrive):
    try:
        ok = fn()
    except Exception as e:  # noqa
        note(fn.__name__, repr(e), 'warning')
    if ok:
        break
if not ok:
    note('fetch', 'could not obtain ' + H5, 'error')
    sys.exit(1)
print('got', OUT / H5, (OUT / H5).stat().st_size)
