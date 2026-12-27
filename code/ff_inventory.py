"""Inventory of the Farm-Flow raw captures: per month and class, number of pcap files, packets, and
the first/last packet timestamp (read from the pcap headers, no external library)."""
import struct
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(sys.argv[1])


def pcap_span(path):
    """(first_ts, last_ts, n_packets) of a classic libpcap file."""
    with open(path, "rb") as f:
        gh = f.read(24)
        if len(gh) < 24:
            return None
        magic = gh[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            end, nano = "<", magic == b"\x4d\x3c\xb2\xa1"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            end, nano = ">", magic == b"\xa1\xb2\x3c\x4d"
        elif magic == b"\x0a\x0d\x0d\x0a":
            return pcapng_span(path)
        else:
            return ("pcapng?", None, 0)
        first = last = None
        n = 0
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            sec, frac, incl, _ = struct.unpack(end + "IIII", h)
            ts = sec + frac / (1e9 if nano else 1e6)
            first = ts if first is None else first
            last = ts
            n += 1
            f.seek(incl, 1)
        return first, last, n


def pcapng_span(path):
    """(first_ts, last_ts, n_packets) of a pcapng file; timestamps of Enhanced Packet Blocks,
    microsecond resolution unless an Interface Description Block sets if_tsresol."""
    first = last = None
    n = 0
    resol = {}
    with open(path, "rb") as f:
        data = f.read()
    off, end = 0, "<"
    while off + 12 <= len(data):
        btype = struct.unpack_from("<I", data, off)[0]
        if btype == 0x0A0D0D0A:                                # section header: byte order
            bom = data[off + 8:off + 12]
            end = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
        btype, blen = struct.unpack_from(end + "II", data, off)
        if blen < 12 or off + blen > len(data):
            break
        if btype == 0x00000001:                                # interface description
            iface = len(resol)
            res = 1e-6
            o = off + 16
            while o + 4 <= off + blen - 4:
                code, ln = struct.unpack_from(end + "HH", data, o)
                if code == 0:
                    break
                if code == 9 and ln >= 1:
                    v = data[o + 4]
                    res = 2.0 ** -(v & 0x7F) if v & 0x80 else 10.0 ** -v
                o += 4 + ((ln + 3) // 4) * 4
            resol[iface] = res
        elif btype == 0x00000006:                              # enhanced packet
            iface, hi, lo = struct.unpack_from(end + "III", data, off + 8)
            ts = ((hi << 32) | lo) * resol.get(iface, 1e-6)
            first = ts if first is None else min(first, ts)
            last = ts if last is None else max(last, ts)
            n += 1
        off += blen
    return first, last, n


stats = defaultdict(lambda: dict(files=0, pkts=0, t0=None, t1=None, days=set()))
for p in sorted((ROOT / "Captures").rglob("*.pcap")):
    month, cls = p.parts[-3], p.parts[-2]
    r = pcap_span(p)
    st = stats[(month, cls)]
    st["files"] += 1
    if r and r[0] not in (None, "pcapng?"):
        st["pkts"] += r[2]
        st["t0"] = r[0] if st["t0"] is None else min(st["t0"], r[0])
        st["t1"] = r[1] if st["t1"] is None else max(st["t1"], r[1])
        st["days"].add(datetime.fromtimestamp(r[0], timezone.utc).date())
    elif r and r[0] == "pcapng?":
        st["pcapng"] = st.get("pcapng", 0) + 1

fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M") if t else "-"
print(f"{'month':8} {'class':14} {'files':>6} {'packets':>10}  first (UTC)        last (UTC)         days")
for (m, c), st in sorted(stats.items()):
    print(f"{m:8} {c:14} {st['files']:6d} {st['pkts']:10d}  {fmt(st['t0']):18} {fmt(st['t1']):18} {len(st['days'])}"
          + (f"  pcapng:{st['pcapng']}" if st.get("pcapng") else ""))
