#!/usr/bin/env python3
"""Fetch Quest firmware from an archive *you* point at and build the Frame models from it.

Nothing Meta-owned ships with this repo. This script downloads (or reads) the OTA zips you choose,
pulls the hand tracking models out of the ODM partition, and runs the decode/export tools in this
folder on them. What it writes holds Meta's weights: it's for your own use, keep it private.

  python3 fetch_and_build.py --archive <archive URL> --out <dir>
  python3 fetch_and_build.py --zip q3_53145330025800520.zip --out <dir>
  python3 fetch_and_build.py --zip https://.../q3_53145330025800520.zip --out <dir> --stage <dir>

--zip takes a local OTA zip or a direct URL to one (repeat it to offer several; --build picks which is used).
The build number comes from the file name (<dev>_<build>.zip) or, failing that, the zip's own OTA metadata.
--stage copies just the files the Frame's tracker loads into one folder (the installer copies that folder over).
After a successful run only <out>/onnx is kept: the unpacked firmware, downloads and intermediate files are deleted
(--keep-firmware keeps them; a failed run keeps them so a rerun skips the download).
Exit status: 0 when the hand pose model (DPE) was built, 1 otherwise (detector and microgestures are extras).

Archive: the base URL of a firmware archive with one page per device (`<archive>/Quest_3_firmware`) that
links the OTA zips by file name (`q3_<build>.zip`). No archive is built in: pass the one you use.
Only the ODM partition is fetched. If the server supports HTTP range requests that's a few hundred MB
instead of the whole 1.4 GB zip; if not, the whole zip is downloaded to <out>/cache first.

Builds (each step is skipped with a message if its file or a Python package is missing):
  main build (default: the tested Quest 3 build 53145330025800520 or 53145330010400520; --build <n> or newest)
    DPEV32MG.ptez -> fwdpe_{1view,2view,scale}[_int8].onnx (with the mv_img_features output for the microgestures);
                     head biases come from the context (--dpe-params uses a fitted head32_params.pt instead)
    DET_ENC_V81.ptl -> det_v81.onnx, det_v81_int8.onnx
    defaultProfile.msgpack -> hand_model.json (Meta's generic hand, the tracker's skeleton; replaces UmeTrack's),
                     defaultfbx_restSkeletons.msgpack -> meta_rest_skeletons.json (reference only)
    MGV32MG.ptl     -> mg_v32.onnx, mg_v32_float.onnx
  surface build (default 53145330026600520, the Quest 3 build known to ship them, when the main build hasn't; --no-surface
  to skip)
    STPV32_Day0.ptez -> stp_v32.onnx, stp_v32_int8.onnx (surface touchpad, experimental; the one Meta pairs with DPE V32)
    SKBV32_Day0.ptez -> skb_v32.onnx, skb_v32_int8.onnx (surface keyboard, experimental; the main build's
                       hand_model.json carries the points it reads)
    The _int8 files (int8_weights.py) hold Meta's own int8 weights and are what the Frame gets; the float ones stay
    on the PC (replay tools).

No third-party packages are needed for fetching and unpacking (zip, payload.bin, ext4 are read here).
The build steps need the packages in requirements.txt at the repo root (torch, onnx, numpy, msgpack, and truststore for downloads; Python 3.11-3.13);
no executorch (pte_read.py reads .pte).
Every model is checked against the file the tools were tested on; newer model versions are flagged (--scan only reports).
"""
import argparse, bz2, html, io, lzma, os, re, struct, subprocess, sys, threading, urllib.error, urllib.parse, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {'User-Agent': 'frame-hand-tracking-fetch/1.0'}
# Builds checked to carry the models these tools were made and tested with (same files in each, see KNOWN).
# DPEV32MG, MGV32MG and DET_ENC_V81 are also byte-identical in Quest 3S build 4183210012200610.
MAIN_BUILDS = ['53145330025800520', '53145330010400520']   # Quest 3: DPEV32MG, MGV32MG, DET_ENC_V81
SURFACE_BUILDS = ['53145330026600520']  # Quest 3: STPV32_Day0, SKBV32_Day0 (surface touchpad and keyboard)
# sha256 of the model files the tools were built and checked against. A different file (a newer firmware's model)
# may still convert, but its output is unchecked: the build says so.
KNOWN = {
    'DPEV32MG.ptez': 'd4333db07519c3b953fa3b531bd3d19cb58abc65fd28f639162b62950579ab3a',
    'MGV32MG.ptl': '9d718646a1953055f4f3b4602383a0f6107603c8ef904efd0d7869353ef75a6a',
    'DET_ENC_V81.ptl': '68dd5e67fcd3c7b2a68d874543269a81cd87b0cc5ec81aa02dceb38bce0e2133',
    'STPV32_Day0.ptez': '75054140ec02fdd86951e4ebde39ac0baaf33080564e60d4e8bc4972383a40ed',
    'SKBV32_Day0.ptez': '2084279354384d614773adb7ebd3508f63e9266eb19ab9f9660e33aeeda77b6b',
    'defaultProfile.msgpack': '10282731f703669daa10040612a9d48a8cb133c17050da0c1aabbc41dc287ea8',
}
RUNTIME = 'etc/handtracking/runtime'
# Meta's hand smoothing and prediction are code, not a model: this library in the same partition. Ours was rebuilt from
# its V204 hand presets and the V80 pointer preset, so --scan reports when the library is no longer the one we studied.
MOTION_LIB = 'lib64/horizonos.perception.tracking.ITrackedDataSource.hands.so'
MOTION_SHA = 'f4d649f37af14ab9185378841e5c888b5ee9285b14aaf8491f796b55235c227d'
MOTION_NEWEST = 209  # the highest preset version in that library
# What the Frame's tracker loads (models/umetrack): Meta's hand pose model (float + int8, with the hand sizing
# model), the detector, microgestures, the surface touchpad and keyboard. Missing extras are
# simply left out.
FRAME_FILES = ['fwdpe_1view.onnx', 'fwdpe_1view_int8.onnx', 'fwdpe_2view.onnx', 'fwdpe_2view_int8.onnx',
               'fwdpe_scale.onnx', 'fwdpe_scale_int8.onnx', 'det_v81_int8.onnx', 'mg_v32.onnx',
               'stp_v32_int8.onnx', 'skb_v32_int8.onnx', 'hand_model.json']
# sha256 of what these tools build from the KNOWN files (checked identical on Linux and Windows, Python 3.11-3.13,
# torch 2.15 / onnx 1.23). A different torch or onnx version may write different bytes for the same model: the run
# then reports it (--strict makes that an error).
BUILT = {
    'det_v81.onnx': 'b6c740fd8b238a13c0396aa3d3e6c4e58f636e866e14e00f8d63b9da75ba3d72',
    'det_v81_int8.onnx': '6b41bb29c1bb16c1801dc069c0c041796f570b3d0e256fcf505147a37435def5',
    'fwdpe_1view.onnx': 'e079ac4ccb7bb481abf07b164dd0ab38f1ef92c269fc5ebf66ce3f6a8dd60f7e',
    'fwdpe_1view_int8.onnx': 'e6c2b0b22cfe199347716f5d0bda00b58442311df9884fe7e9436b82d6e70196',
    'fwdpe_2view.onnx': 'f943fb3183b1462d895608e3d23e73dedee7c51f964a2430de8593a8543d42c9',
    'fwdpe_2view_int8.onnx': '1947e6fda9f9e77d492d42fb029e05dcdcfd6281a50e6cc674a694359348fa91',
    'fwdpe_scale.onnx': '1d9c118a2f19392f2723ae03b60883cf857df7ec3ececae3c872e3f58d641c77',
    'fwdpe_scale_int8.onnx': '59a09e66f41f41d19433e4ee6e1dc7f5f0f531845aa92a73480ebf1517419f0a',
    'hand_model.json': '9a26c1958fbc2012fe0896facf1594946633d5f2895b9aee810f69a569ee06b2',
    'meta_rest_skeletons.json': '7ee0a409c44de0a715a66797be8800f77b6139575f713577f6baabf38c2d3ecd',
    'mg_v32.onnx': '960eeecab93ddd2db4c6169a4f0573f5a4cb0c4a858bfb98d6dd6bbd446a8470',
    'mg_v32_float.onnx': '6872ddf82d5aad4b7a101a72ca982e5d105ca4eba2981fac3588b25fd446cfde',
    'stp_v32.onnx': 'a28f819e63cbbfc18af229ec335ee568fe371606b2c1c3e02871e632096a3a23',
    'stp_v32_int8.onnx': 'e07d69a5af2c99dc4620cbdad140b062db78ba56686af4478d05fc657e3f190f',
    'skb_v32.onnx': '88b64e03d38d10f8472f2d3f13a8601716bf17e3e149516f9f88149eb2f9287f',
    'skb_v32_int8.onnx': 'a4cfec71be403ca4ab1eef5fc0ce8f17a43fd8afef93fbe26db345a330f9ca53',
}
NEEDED = ['torch', 'onnx', 'numpy', 'msgpack']  # = requirements.txt at the repo root


def log(*a): print(*a, flush=True)


def use_system_certs():
    """Check HTTPS certificates with the operating system's own verifier (as browsers do), via truststore.

    Python's built-in check can fail on a site that works in the browser, e.g. when the server sends an expired
    intermediate certificate that Windows works around by fetching the current one. Returns False without truststore."""
    try:
        import truststore
    except ImportError:
        return False
    truststore.inject_into_ssl()
    return True


# ------------------------------------------------------------------ byte sources
THREADS = 8  # parallel range requests / decompression (--threads)


class LocalSrc:
    def __init__(s, path):
        s.f = open(path, 'rb'); s.size = os.path.getsize(path); s.name = path; s.lock = threading.Lock()

    def read(s, off, n):
        with s.lock:  # one file handle shared by the worker threads
            s.f.seek(off); return s.f.read(n)


class HttpSrc:
    """Random access over HTTP range requests."""
    def __init__(s, url):
        s.url, s.name = url, url
        r = urllib.request.urlopen(urllib.request.Request(url, headers={**UA, 'Range': 'bytes=0-0'}), timeout=60)
        if r.status != 206:
            r.close(); raise IOError('no range support')
        s.size = int(r.headers['Content-Range'].split('/')[-1]); r.close()
        s.fetched = 0; s.lock = threading.Lock()

    def read(s, off, n):
        if n <= 0: return b''
        for attempt in range(4):
            try:
                req = urllib.request.Request(s.url, headers={**UA, 'Range': f'bytes={off}-{off + n - 1}'})
                with urllib.request.urlopen(req, timeout=120) as r:
                    assert r.status == 206, r.status
                    d = r.read()
                if len(d) == n:
                    with s.lock: s.fetched += n
                    return d
            except Exception as e:
                if attempt == 3: raise
                log('  retry', off, n, e)
        raise IOError('short read')


def download(url, path):
    tmp = path + '.part'
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    req = urllib.request.Request(url, headers={**UA, **({'Range': f'bytes={have}-'} if have else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        mode = 'ab' if r.status == 206 else 'wb'
        total = int(r.headers.get('Content-Length', 0)) + (have if mode == 'ab' else 0)
        done = have if mode == 'ab' else 0
        with open(tmp, mode) as f:
            while True:
                b = r.read(1 << 20)
                if not b: break
                f.write(b); done += len(b)
                if total and (done >> 20) % 100 == 0: log(f'  {done >> 20}/{total >> 20} MB')
    os.replace(tmp, path); return path


def open_zip_source(where, cache):
    if not where.startswith(('http://', 'https://')):
        return LocalSrc(where)
    try:
        return HttpSrc(where)
    except Exception as e:
        log(f'  range requests not available ({e}); downloading the whole zip')
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, urllib.parse.unquote(where.rsplit('/', 1)[-1]))
        if not os.path.exists(path): download(where, path)
        return LocalSrc(path)


# ------------------------------------------------------------------ archive index
def list_builds(archive, device):
    # The archive's base URL; its device page (<archive>/Quest_3_firmware) pasted instead works too.
    sub = device.replace(' ', '_') + '_firmware'
    base = archive.split('?')[0].rstrip('/')
    page = base if base.rsplit('/', 1)[-1].lower() == sub.lower() else base + '/' + sub
    log('index:', page)
    txt = urllib.request.urlopen(urllib.request.Request(page, headers=UA), timeout=60).read().decode('utf-8', 'replace')
    builds = {}

    def add(url, text=''):
        url = urllib.parse.urljoin(page, html.unescape(url).strip())
        fn = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit('/', 1)[-1])
        b = re.match(r'(?:[A-Za-z0-9]+_)?(\d{10,})\.zip$', fn) or re.fullmatch(r'\s*(\d{10,})\s*', text or '')
        if b and b.group(1) not in builds: builds[b.group(1)] = urllib.parse.quote(url, safe=':/%?=&')
    # <a href="...">text</a>: a link to a .zip named <build>.zip or <dev>_<build>.zip, or a link whose text is the build
    for m in re.finditer(r'<a\b[^>]*?href\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>', txt, re.S | re.I):
        add(m.group(1), re.sub(r'<[^>]+>', '', html.unescape(m.group(2))))
    # bare URLs and markdown links
    for m in re.finditer(r'(https?://[^"\'<>()\]\[\s]+?\.zip)', html.unescape(txt)):
        add(m.group(1))
    if not builds: sys.exit(f'no OTA zip links found on {page}')
    return builds


# ------------------------------------------------------------------ zip + payload.bin
def zip_member(src, name):
    tail = src.read(max(0, src.size - 0x10000), min(src.size, 0x10000))
    e = tail.rfind(b'PK\x05\x06'); assert e >= 0, 'not a zip'
    cd_size, cd_off = struct.unpack_from('<II', tail, e + 12)
    z64 = tail.rfind(b'PK\x06\x07')
    if cd_off == 0xFFFFFFFF and z64 >= 0:
        rec = struct.unpack_from('<Q', tail, z64 + 8)[0]
        r = src.read(rec, 56); cd_size, cd_off = struct.unpack_from('<QQ', r, 40)
    cd = src.read(cd_off, cd_size); p = 0
    while p < len(cd) and cd[p:p + 4] == b'PK\x01\x02':
        meth = struct.unpack_from('<H', cd, p + 10)[0]
        csz, usz = struct.unpack_from('<II', cd, p + 20)
        nl, xl, cl = struct.unpack_from('<HHH', cd, p + 28)
        lho = struct.unpack_from('<I', cd, p + 42)[0]
        fn = cd[p + 46:p + 46 + nl].decode()
        if fn == name:
            ex = cd[p + 46 + nl:p + 46 + nl + xl]; q = 0
            while q + 4 <= len(ex):
                hid, hl = struct.unpack_from('<HH', ex, q)
                if hid == 1:
                    vals = list(struct.unpack_from('<%dQ' % (hl // 8), ex, q + 4)); k = 0
                    if usz == 0xFFFFFFFF: usz = vals[k]; k += 1
                    if csz == 0xFFFFFFFF: csz = vals[k]; k += 1
                    if lho == 0xFFFFFFFF: lho = vals[k]
                q += 4 + hl
            lh = src.read(lho, 30); assert lh[:4] == b'PK\x03\x04'
            data = lho + 30 + sum(struct.unpack_from('<HH', lh, 26))
            assert meth == 0, f'{name} is compressed in the zip (method {meth})'
            return data, usz
        p += 46 + nl + xl + cl
    raise KeyError(name)


def read_member(src, name):
    """A small zip member's bytes (stored or deflated)."""
    tail = src.read(max(0, src.size - 0x10000), min(src.size, 0x10000))
    e = tail.rfind(b'PK\x05\x06'); assert e >= 0, 'not a zip'
    cd_size, cd_off = struct.unpack_from('<II', tail, e + 12)
    z64 = tail.rfind(b'PK\x06\x07')
    if cd_off == 0xFFFFFFFF and z64 >= 0:
        rec = struct.unpack_from('<Q', tail, z64 + 8)[0]
        cd_size, cd_off = struct.unpack_from('<QQ', src.read(rec, 56), 40)
    cd = src.read(cd_off, cd_size); p = 0
    while p < len(cd) and cd[p:p + 4] == b'PK\x01\x02':
        meth = struct.unpack_from('<H', cd, p + 10)[0]
        csz = struct.unpack_from('<I', cd, p + 20)[0]
        nl, xl, cl = struct.unpack_from('<HHH', cd, p + 28)
        lho = struct.unpack_from('<I', cd, p + 42)[0]
        if cd[p + 46:p + 46 + nl].decode('utf-8', 'replace') == name and csz < (64 << 20):
            lh = src.read(lho, 30)
            raw = src.read(lho + 30 + sum(struct.unpack_from('<HH', lh, 26)), csz)
            return raw if meth == 0 else zlib.decompress(raw, -15)
        p += 46 + nl + xl + cl
    return None


def zip_build_id(where, cache):
    """Build number of an OTA zip: from its file name, else its META-INF metadata (post-build-incremental)."""
    m = re.search(r'(?:^|_)(\d{10,})\.zip$', urllib.parse.unquote(os.path.basename(urllib.parse.urlsplit(where).path)))
    if m: return m.group(1)
    try:
        src = LocalSrc(where) if not where.startswith(('http://', 'https://')) else HttpSrc(where)
        md = read_member(src, 'META-INF/com/android/metadata')
        if isinstance(src, LocalSrc): src.f.close()
        if md:
            m = re.search(rb'post-build-incremental=(\d+)', md) or re.search(rb'post-build=[^\n]*/(\d{10,}):', md)
            if m: return m.group(1).decode()
    except Exception as e:
        log(f'  {where}: couldn\'t read its metadata ({e})')
    return None


def pb_fields(b):
    """Minimal protobuf reader: yields (field, wiretype, value)."""
    p = 0
    def varint():
        nonlocal p; v = s = 0
        while True:
            c = b[p]; p += 1; v |= (c & 0x7F) << s; s += 7
            if c < 0x80: return v
    while p < len(b):
        k = varint(); f, w = k >> 3, k & 7
        if w == 0: yield f, w, varint()
        elif w == 2: n = varint(); yield f, w, b[p:p + n]; p += n
        elif w == 1: yield f, w, b[p:p + 8]; p += 8
        elif w == 5: yield f, w, b[p:p + 4]; p += 4
        else: raise ValueError('wire type %d' % w)


def payload_partition(src, part, out_path):
    """Write one partition image from payload.bin (full OTA: REPLACE / REPLACE_XZ / REPLACE_BZ / ZERO)."""
    base, _ = zip_member(src, 'payload.bin')
    hdr = src.read(base, 24); assert hdr[:4] == b'CrAU', 'payload.bin magic'
    ver, msize = struct.unpack('>QQ', hdr[4:20]); sigsize = struct.unpack('>I', hdr[20:24])[0]
    man = src.read(base + 24, msize); data0 = base + 24 + msize + sigsize
    bs, parts = 4096, []
    for f, w, v in pb_fields(man):
        if f == 3 and w == 0: bs = v
        if f == 13: parts.append(v)
    names = []
    for pv in parts:
        name, ops = None, []
        for f, w, v in pb_fields(pv):
            if f == 1: name = v.decode()
            if f == 8: ops.append(v)
        names.append(name)
        if name != part: continue
        plan = []  # (type, data offset, data length, extents)
        for opb in ops:
            t = off = ln = 0; ext = []
            for f, w, v in pb_fields(opb):
                if f == 1: t = v
                elif f == 2: off = v
                elif f == 3: ln = v
                elif f == 6:
                    e = dict((ff, vv) for ff, ww, vv in pb_fields(v)); ext.append((e.get(1, 0), e.get(2, 0)))
            if t not in (0, 1, 6, 8): sys.exit(f'unsupported payload op {t} (delta OTA? use a full OTA zip)')
            plan.append((t, off, ln, ext))
        # Batches of operations whose data sit back to back (one range request each, up to 8 MB).
        batches, cur = [], []
        for op in plan:
            if cur and (op[0] == 6 or cur[-1][0] == 6 or op[1] != cur[-1][1] + cur[-1][2] or
                        op[1] + op[2] - cur[0][1] > (8 << 20)):
                batches.append(cur); cur = []
            cur.append(op)
        if cur: batches.append(cur)

        def work(batch):
            if batch[0][0] == 6:  # ZERO
                return [(ext, None) for _, _, _, ext in batch]
            raw = src.read(data0 + batch[0][1], batch[-1][1] + batch[-1][2] - batch[0][1])
            out = []
            for t, off, ln, ext in batch:
                d = raw[off - batch[0][1]:off - batch[0][1] + ln]
                out.append((ext, lzma.decompress(d) if t == 8 else bz2.decompress(d) if t == 1 else d))
            return out

        with open(out_path, 'wb') as o, ThreadPoolExecutor(max_workers=THREADS) as pool:
            # Keep a few batches per thread in flight; write them in order as they finish.
            pending, it, done = [], iter(batches), 0
            for b in it:
                pending.append(pool.submit(work, b))
                if len(pending) >= 3 * THREADS: break
            while pending:
                for ext, d in pending.pop(0).result():
                    p = 0
                    for start, n in ext:
                        o.seek(start * bs)
                        o.write(d[p:p + n * bs] if d is not None else bytes(n * bs)); p += n * bs
                done += 1
                nxt = next(it, None)
                if nxt is not None: pending.append(pool.submit(work, nxt))
                if done * 10 // len(batches) != (done - 1) * 10 // len(batches) or done == len(batches):
                    log(f'  {part}: {done * 100 // len(batches)}%')
        return out_path
    sys.exit(f'partition {part} not in payload ({names})')


# ------------------------------------------------------------------ ext4 (read-only)
class Ext4:
    def __init__(s, path):
        s.f = open(path, 'rb'); sb = s.rd(1024, 1024)
        magic = struct.unpack_from('<H', sb, 56)[0]
        if magic != 0xEF53:
            if struct.unpack_from('<I', sb, 0)[0] == 0xE0F5E1E2:
                sys.exit('this ODM image is EROFS; extract it with fsck.erofs --extract and pass --odm-dir')
            sys.exit('ODM image is not ext4')
        s.bsz = 1024 << struct.unpack_from('<I', sb, 24)[0]
        s.ipg = struct.unpack_from('<I', sb, 40)[0]
        s.isz = struct.unpack_from('<H', sb, 88)[0]
        inc = struct.unpack_from('<I', sb, 96)[0]
        s.dsz = struct.unpack_from('<H', sb, 254)[0] if inc & 0x80 else 32
        s.gdt = (struct.unpack_from('<I', sb, 20)[0] + 1) * s.bsz

    def rd(s, off, n): s.f.seek(off); return s.f.read(n)

    def inode(s, ino):
        g, i = divmod(ino - 1, s.ipg)
        gd = s.rd(s.gdt + g * s.dsz, s.dsz)
        tbl = struct.unpack_from('<I', gd, 8)[0] | ((struct.unpack_from('<I', gd, 0x28)[0] << 32) if s.dsz >= 64 else 0)
        return s.rd(tbl * s.bsz + i * s.isz, s.isz)

    def _extents(s, node, out):
        mg, n, _, dep = struct.unpack_from('<HHHH', node, 0); assert mg == 0xF30A, 'extent magic'
        for k in range(n):
            e = node[12 + 12 * k:24 + 12 * k]
            if dep == 0:
                lb, ln, hi, lo = struct.unpack('<IHHI', e)
                out.append((lb, (hi << 32) | lo, ln if ln <= 32768 else ln - 32768, ln > 32768))
            else:
                lb, lo, hi = struct.unpack_from('<IIH', e)
                s._extents(s.rd(((hi << 32) | lo) * s.bsz, s.bsz), out)
        return out

    def data(s, ino):
        nd = s.inode(ino)
        size = struct.unpack_from('<I', nd, 4)[0] | (struct.unpack_from('<I', nd, 108)[0] << 32)
        flags = struct.unpack_from('<I', nd, 32)[0]
        blk = nd[40:100]
        if flags & 0x10000000: return blk[:size]                   # inline data
        buf = bytearray(size)
        if flags & 0x80000:
            for lb, pb, ln, unwritten in s._extents(blk, []):
                if unwritten: continue
                o = lb * s.bsz; d = s.rd(pb * s.bsz, ln * s.bsz)[:max(0, size - o)]
                buf[o:o + len(d)] = d
        else:                                                      # classic block map
            ptrs = list(struct.unpack('<15I', blk)); per = s.bsz // 4; lst = ptrs[:12]
            def ind(b, lvl):
                if not b: return [0] * (per ** lvl)
                v = struct.unpack('<%dI' % per, s.rd(b * s.bsz, s.bsz))
                return list(v) if lvl == 1 else [x for y in v for x in ind(y, lvl - 1)]
            nb = -(-size // s.bsz)
            for lvl, b in ((1, ptrs[12]), (2, ptrs[13]), (3, ptrs[14])):
                if len(lst) >= nb: break
                lst += ind(b, lvl)
            for k, b in enumerate(lst[:nb]):
                if b: d = s.rd(b * s.bsz, s.bsz); buf[k * s.bsz:k * s.bsz + len(d)] = d[:size - k * s.bsz]
        return bytes(buf)

    def mode(s, ino): return struct.unpack_from('<H', s.inode(ino), 0)[0]

    def listdir(s, ino):
        d, p, out = s.data(ino), 0, {}
        while p + 8 <= len(d):
            i, rl, nl = struct.unpack_from('<IHB', d, p)
            if rl < 8: break
            if i and nl: out[d[p + 8:p + 8 + nl].decode('utf-8', 'replace')] = i
            p += rl
        return out

    def lookup(s, path):
        ino = 2
        for part in [x for x in path.split('/') if x]:
            ino = s.listdir(ino).get(part)
            if ino is None: return None
        return ino

    def extract(s, path, dest):
        ino = s.lookup(path)
        if ino is None: return 0
        n = 0
        def walk(ino, dst):
            nonlocal n
            if s.mode(ino) & 0xF000 == 0x4000:
                os.makedirs(dst, exist_ok=True)
                for name, i in s.listdir(ino).items():
                    if name not in ('.', '..'): walk(i, os.path.join(dst, name))
            elif s.mode(ino) & 0xF000 == 0x8000:
                open(dst, 'wb').write(s.data(ino)); n += 1
        walk(ino, dest); return n


def pull_runtime(where, build, out):
    """ODM /etc/handtracking/runtime of one build -> <out>/fw/<build>/runtime."""
    import shutil
    dst = os.path.join(out, 'fw', build, 'runtime')
    img = os.path.join(out, 'fw', build, 'odm.img')
    if os.path.isdir(dst) and os.listdir(dst):
        if os.path.exists(img): os.remove(img)  # left over from an interrupted run
        log(f'[{build}] runtime already extracted'); return dst
    os.makedirs(os.path.join(out, 'fw', build), exist_ok=True)
    log(f'[{build}] {where}')
    src = open_zip_source(where, os.path.join(out, 'cache'))
    try:
        payload_partition(src, 'odm', img)
        if isinstance(src, HttpSrc): log(f'  fetched {src.fetched >> 20} MB of {src.size >> 20} MB')
    finally:
        if isinstance(src, LocalSrc): src.f.close()
    tmp = dst + '.part'  # renamed only when complete, so an interrupted run never looks extracted
    if os.path.isdir(tmp): shutil.rmtree(tmp)
    fs = Ext4(img)
    try:
        n = fs.extract(RUNTIME, tmp)
        fs.extract(MOTION_LIB, os.path.join(out, 'fw', build, 'motion.so'))  # for check_motion; not in every build
    finally:
        fs.f.close()  # Windows can't delete a file that's still open
    if not n: sys.exit(f'[{build}] /{RUNTIME} not found in the ODM image')
    if os.path.isdir(dst): os.rmdir(dst)  # an empty one from an earlier failed run
    os.replace(tmp, dst)
    log(f'  {n} files -> {dst}')
    os.remove(img)
    return dst


# ------------------------------------------------------------------ model check
def check_models(rt, build):
    """Compare a build's hand tracking models with the ones the tools were tested on; flag newer versions."""
    import hashlib
    files = {f: os.path.join(dp, f) for dp, _, fs in os.walk(rt) for f in fs}
    log(f'[{build}] models:')
    same = True
    for name, want in KNOWN.items():
        if name not in files: continue
        got = hashlib.sha256(open(files[name], 'rb').read()).hexdigest()
        same &= got == want
        log(f'  {name:16s} ' + ('same as the tested model' if got == want else
                                f'DIFFERENT from the tested model (sha256 {got[:16]}...): converts, but unchecked'))
    ver = lambda f, fam: int(m.group(1)) if (m := re.match(fam + r'V(\d+)', f)) else -1
    for fam, cur in (('DPE', 32), ('MG', 32), ('DET_ENC_', 81), ('STP', 32), ('SKB', 32)):
        newer = sorted(f for f in files if ver(f, fam) > cur and f.endswith(('.ptl', '.ptez', '.pte')))
        if newer: log(f'  NEWER than the tools support: {", ".join(newer)} (worth decoding)')
    others = sorted(f for f in files if f.endswith(('.ptl', '.ptez', '.pte')) and f not in KNOWN
                    and not any(ver(f, fam) > cur for fam, cur in (('DPE', 32), ('MG', 32), ('DET_ENC_', 81), ('STP', 32), ('SKB', 32))))
    if others: log('  also in this build: ' + ', '.join(others))
    return same


def check_motion(rt):
    """Compare the build's hand smoothing and prediction code with the version ours follows."""
    import hashlib
    path = os.path.join(os.path.dirname(rt), 'motion.so')
    if not os.path.isfile(path):
        log('  hand smoothing and prediction code: DIFFERENT, not where it used to be in this build'); return
    data = open(path, 'rb').read()
    got = hashlib.sha256(data).hexdigest()
    if got == MOTION_SHA:
        log('  hand smoothing and prediction code: same as the tested version'); return
    # The presets' names carry their version (HandsVR30hzUpsamplingV204).
    presets = {m.group(1).decode() for m in re.finditer(rb'HandPoseSampling\d+((?:Hands|ShellPointers)\w*?V\d+)Ev', data)}
    newer = sorted(n for n in presets if int(n.rsplit('V', 1)[1]) > MOTION_NEWEST)
    log(f'  hand smoothing and prediction code: DIFFERENT from the tested version (sha256 {got[:16]}...), ' +
        (f'new presets: {", ".join(newer)}' if newer else 'no newer presets; their numbers may have changed'))


# ------------------------------------------------------------------ build steps
def run(*args, env=None):
    log('  $', ' '.join(os.path.basename(a) if a.endswith('.py') else a for a in args))
    r = subprocess.run([sys.executable, *args], cwd=HERE, env={**os.environ, **(env or {})})
    return r.returncode == 0


def find(rt, name):
    for dp, _, fs in os.walk(rt):
        if name in fs: return os.path.join(dp, name)
    return None


class Missing(Exception): pass


def have(*mods):
    import importlib.util
    miss = [m for m in mods if importlib.util.find_spec(m) is None]
    if miss: raise Missing('skipped: missing Python packages ' + ', '.join(miss))
    return True


def build_main(rt, out, a, res):
    onnx = os.path.join(out, 'onnx'); work = os.path.join(out, 'work'); os.makedirs(onnx, exist_ok=True); os.makedirs(work, exist_ok=True)
    present = sorted(f for _, _, fs in os.walk(rt) for f in fs if re.match(r'(DPE|DET|MG|STP|SKB)', f))
    log('models in this build:', ', '.join(present))

    log('\n== DPEV32MG (hand pose)')
    ptez = find(rt, 'DPEV32MG.ptez'); pte = find(rt, 'DPEV32MG.pte')
    if not (ptez or pte): res['dpe'] = 'DPEV32MG not in this build (tools support V32 only)'
    else:
        if not pte:
            pte = os.path.join(work, 'DPEV32MG.pte'); run('ptez_unpack.py', ptez, pte)
        ok = run('boltnn_extract_ctx.py', pte, os.path.join(work, 'v32'))
        try:
            ok = ok and have('torch', 'onnx') and run(
                'dpe_v32/export_dpe32_onnx.py', onnx, '--pte', pte, '--ctx', os.path.join(work, 'v32'), '--mg-features',
                *(['--params', a.dpe_params] if a.dpe_params else []))
            res['dpe'] = 'ok' if ok else 'failed'
        except Missing as e: res['dpe'] = str(e); log('  ' + str(e))

    log('\n== Hand skeleton (defaultProfile.msgpack)')
    prof = find(rt, 'defaultProfile.msgpack')
    if not prof: res['hand'] = 'defaultProfile.msgpack not in this build'
    else:
        try:
            rest = find(rt, 'defaultfbx_restSkeletons.msgpack')
            ok = have('msgpack') and run('meta_hand_model.py', prof, os.path.join(onnx, 'hand_model.json'),
                                         *(['--rest-skeletons', rest, os.path.join(onnx, 'meta_rest_skeletons.json')] if rest else []))
            res['hand'] = 'ok' if ok else 'failed'
        except Missing as e: res['hand'] = str(e); log('  ' + str(e))

    log('\n== DET_ENC_V81 (hand detector)')
    det = find(rt, 'DET_ENC_V81.ptl')
    if not det: res['det'] = 'DET_ENC_V81 not in this build'
    else:
        try:
            ok = run('boltnn_extract_ctx.py', det, os.path.join(work, 'det')) and have('torch', 'onnx') and \
                 run('det_v81/export_det_onnx.py', os.path.join(work, 'det_d0.ctx'), onnx)
            res['det'] = 'ok' if ok else 'failed'
        except Missing as e: res['det'] = str(e); log('  ' + str(e))

    log('\n== MGV32MG (microgestures)')
    mg = find(rt, 'MGV32MG.ptl')
    if not mg: res['mg'] = 'MGV32MG not in this build'
    else:
        insp = os.path.join(work, 'inspected', 'MGV32MG')
        try:
            ok = have('torch', 'onnx', 'msgpack') and run('ptl_inspect.py', mg, insp) and \
                 run('mg_v32/export_mg_onnx.py', insp, onnx)
            res['mg'] = 'ok' if ok else 'failed'
        except Missing as e: res['mg'] = str(e); log('  ' + str(e))


def build_surface(rt, out, res):
    onnx = os.path.join(out, 'onnx'); os.makedirs(onnx, exist_ok=True)
    log('\n== STPV32_Day0 (surface touchpad, experimental)')
    stp = find(rt, 'STPV32_Day0.ptez')
    if not stp: res['stp'] = 'STPV32_Day0 not in this build'
    else:
        try:
            ok = have('torch', 'onnx') and run('stp/export_stp_onnx.py', stp, onnx) and \
                 run('int8_weights.py', os.path.join(onnx, 'stp_v32.onnx'), os.path.join(onnx, 'stp_v32_int8.onnx'))
            res['stp'] = 'ok' if ok else 'failed'
        except Missing as e: res['stp'] = str(e); log('  ' + str(e))

    log('\n== SKBV32_Day0 (surface keyboard network, experimental)')
    skb = find(rt, 'SKBV32_Day0.ptez')
    if not skb: res['skb'] = 'SKBV32_Day0 not in this build'
    else:
        try:
            ok = have('torch', 'onnx') and run('skb/export_skb_onnx.py', skb, onnx) and \
                 run('int8_weights.py', os.path.join(onnx, 'skb_v32.onnx'), os.path.join(onnx, 'skb_v32_int8.onnx'))
            res['skb'] = 'ok' if ok else 'failed'
        except Missing as e: res['skb'] = str(e); log('  ' + str(e))


def check_outputs(onnx_dir, inputs_known):
    """Compare each built file with the sha256 of the tested build. Returns the names that differ."""
    import hashlib
    log('\n== output check (sha256 vs the tested build)')
    bad = []
    for name, want in BUILT.items():
        p = os.path.join(onnx_dir, name)
        if not os.path.isfile(p): continue
        got = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        if got == want:
            log(f'  {name:26s} matches')
        else:
            bad.append(name); log(f'  {name:26s} DIFFERENT (sha256 {got[:16]}...)')
    if bad and not inputs_known:
        log('  Expected: this firmware has models other than the tested ones.')
    elif bad:
        import torch, onnx
        same = torch.__version__.startswith('2.15.') and onnx.__version__.startswith('1.23.')
        log(f'  The firmware models were the tested ones, so the difference comes from the build (here: torch '
            f'{torch.__version__}, onnx {onnx.__version__}; tested: torch 2.15, onnx 1.23).\n  ' +
            ('With other versions the files are usually equivalent but unchecked.' if not same else
             'With the same versions this is new: please report it with this log. The files most likely differ only in '
             'the last\n  digit of a few numbers (seen once: one value, outputs within 0.000001).'))
    return bad


def cleanup(out):
    """Delete the unpacked firmware, downloaded zips and intermediate files (Meta's data too), keeping <out>/onnx."""
    import shutil
    freed = 0
    for d in ('fw', 'work', 'cache'):
        p = os.path.join(out, d)
        if not os.path.isdir(p): continue
        freed += sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs)
        shutil.rmtree(p, ignore_errors=True)
        if os.path.isdir(p): log(f'  couldn\'t delete all of {p} (a file in use?)')
    if freed: log(f'cleaned up the firmware and intermediate files ({freed >> 20} MB; --keep-firmware keeps them)')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archive', help='base URL of the firmware archive you use')
    ap.add_argument('--device', default='Quest 3', help='archive page for the main build (default "Quest 3")')
    ap.add_argument('--build', help=f'main build number, or "newest" (default: the tested build, {MAIN_BUILDS[0]}, '
                                    'or the newest if the archive doesn\'t list it)')
    ap.add_argument('--scan', action='store_true', help='only unpack the chosen build and report its models '
                                                        '(new or changed ones flagged); builds nothing')
    ap.add_argument('--surface-build', help=f'Quest 3 build with the surface touchpad and keyboard models (default: the main '
                                            f'build if it has them, else {" or ".join(SURFACE_BUILDS)})')
    ap.add_argument('--no-surface', action='store_true', help='skip the surface touchpad and keyboard')
    ap.add_argument('--zip', action='append', default=[], help='OTA zip (local path or direct URL); repeat for several')
    ap.add_argument('--dpe-params', help='optional fitted head32_params.pt (default: head biases computed from the context)')
    ap.add_argument('--list', action='store_true', help='list the builds on the archive and exit')
    ap.add_argument('--stage', help='also copy the files the Frame loads into this folder')
    ap.add_argument('--threads', type=int, default=THREADS, help=f'parallel downloads / decompression (default {THREADS})')
    ap.add_argument('--strict', action='store_true', help='fail when a built file differs from the tested build')
    ap.add_argument('--keep-firmware', action='store_true',
                    help='keep the unpacked firmware, downloads and intermediate files (<out>/fw, work, cache); by default '
                         'they are deleted after a successful run, leaving only <out>/onnx')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    globals()['THREADS'] = max(1, min(32, a.threads))
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    online = a.archive or any(z.startswith(('http://', 'https://')) for z in a.zip)
    if online and not use_system_certs():
        log('note: truststore isn\'t installed, so HTTPS certificates are checked by Python alone, not like your browser '
            f'("{sys.executable}" -m pip install truststore)')
    if not a.list and not a.scan:
        import importlib.util
        miss = [m for m in NEEDED if importlib.util.find_spec(m) is None]
        # requirements.txt: the repo root (docs/meta_runtime/tools/../../..) or a release's app/ folder (model_tools/..)
        req = next((p for p in (os.path.join(HERE, '..', 'requirements.txt'), os.path.join(HERE, '..', '..', '..', 'requirements.txt'))
                    if os.path.isfile(p)), 'requirements.txt')
        req = os.path.normpath(req)
        if miss: sys.exit('missing Python packages: ' + ' '.join(miss) + f'\n  install: "{sys.executable}" -m pip install -r "{req}"')
        if sys.version_info < (3, 11): log(f'note: Python {sys.version.split()[0]}; tested with 3.11-3.13')

    local = {}
    for z in a.zip:
        if not z.startswith(('http://', 'https://')) and not os.path.isfile(z): sys.exit(f'{z}: no such file')
        b = zip_build_id(z, os.path.join(out, 'cache'))
        if not b: sys.exit(f'can\'t tell which build {z} is (name it <dev>_<build>.zip, e.g. q3_53145330025800520.zip)')
        log(f'{z}: build {b}')
        local[b] = z
    if not a.archive and not local: sys.exit('pass --archive <URL> or --zip <OTA zip or URL>')

    builds = {}
    if a.archive:
        builds = list_builds(a.archive, a.device)
        if a.list:
            for b in sorted(builds, key=int): print(b, builds[b])
            return
    avail = {**builds, **local}
    if a.build == 'newest':
        main_build = max(avail, key=int)
    elif a.build:
        main_build = a.build
    else:
        main_build = next((b for b in MAIN_BUILDS if b in avail), None)
        if not main_build:
            main_build = max(avail, key=int)
            log(f'note: none of the tested builds ({", ".join(MAIN_BUILDS)}) given; using {main_build}')
    q3_page = builds if a.device == 'Quest 3' else (list_builds(a.archive, 'Quest 3') if a.archive else {})
    if not a.no_surface and not a.surface_build:
        a.surface_build = next((b for b in SURFACE_BUILDS if b in local or b in q3_page), None)
    log(f'main build {main_build}' +
        ('' if a.no_surface or not a.surface_build else f', surface build {a.surface_build} (if the main one lacks them)'))

    def where(b):
        if b in local: return local[b]
        if b in builds: return builds[b]
        sys.exit(f'build {b}: not on the archive page and no --zip given')

    res = {}
    rt = pull_runtime(where(main_build), main_build, out)
    inputs_known = check_models(rt, main_build)
    srt = None
    if not a.no_surface:
        if find(rt, 'SKBV32_Day0.ptez') or find(rt, 'STPV32_Day0.ptez') or a.surface_build in (None, main_build):
            srt = rt
        else:
            srt = pull_runtime(where(a.surface_build, q3_page), a.surface_build, out)
            inputs_known &= check_models(srt, a.surface_build)
    if a.scan:
        check_motion(rt)
        if not a.keep_firmware: cleanup(out)
        return
    for step in (lambda: build_main(rt, out, a, res),
                 None if srt is None else lambda: build_surface(srt, out, res)):
        if step is None: continue
        try: step()
        except Missing as e:
            log('  ' + str(e)); res.setdefault('note', []).append(str(e))

    bad = check_outputs(os.path.join(out, 'onnx'), inputs_known)
    log('\n== summary')
    for k, v in res.items():
        if k != 'note': log(f'  {k:4s} {v}')
    log('  output files ' + (f'DIFFERENT from the tested build: {", ".join(bad)}' if bad else 'all match the tested build (sha256)'))
    log(f'ONNX files: {os.path.join(out, "onnx")}  (they hold Meta\'s weights: keep them private)')
    if a.stage:
        import shutil
        os.makedirs(a.stage, exist_ok=True)
        got = [f for f in FRAME_FILES if os.path.isfile(os.path.join(out, 'onnx', f))]
        for f in got: shutil.copy2(os.path.join(out, 'onnx', f), os.path.join(a.stage, f))
        log(f'staged for the Frame: {", ".join(got) or "nothing"} -> {a.stage}')
    ok = res.get('dpe') == 'ok' and not (a.strict and bad)
    if a.strict and bad: log('--strict: built files differ from the tested build')
    if ok and not a.keep_firmware:
        cleanup(out)
    elif not ok:
        log(f'kept {os.path.join(out, "fw")} and {os.path.join(out, "work")} for a retry (a rerun skips the download)')
    sys.exit(0 if ok else 1)


def friendly_network_error(e):
    msg = str(getattr(e, 'reason', e))
    if 'CERTIFICATE_VERIFY_FAILED' in msg or isinstance(getattr(e, 'reason', None), __import__('ssl').SSLCertVerificationError):
        have_ts = use_system_certs()
        sys.exit(f'HTTPS certificate check failed: {msg}\n'
                 + ('  Your system also rejects this site\'s certificate (does it work in a browser? is the PC\'s clock right?).\n'
                    if have_ts else
                    f'  If the site works in your browser, install truststore so Python checks certificates the same way:\n'
                    f'    "{sys.executable}" -m pip install truststore\n')
                 + '  Or use OTA zips you already have: --zip <q3_<build>.zip> (repeat for each build).')
    sys.exit(f'network error: {msg}\n  Check the URL and your connection, or use local OTA zips with --zip.')


if __name__ == '__main__':
    try:
        main()
    except urllib.error.URLError as e:
        friendly_network_error(e)
