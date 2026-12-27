"""Farm-Flow: bidirectional flow extraction from the released captures (pcap / pcapng) with dpkt.
One documented extractor; keeps capture time and endpoints (as metadata, not features); includes ARP,
which Zeek-based flow tables omit.

Flow key: IP protocol + unordered endpoint pair (+ ports for TCP/UDP); ARP: (sender MAC, target MAC).
Direction: the first packet's sender is 'fwd'. Timeouts: idle 120 s, active 60 s (one record per connection-minute); TCP flows also end
after FIN in both directions or RST.

usage: python -I ff_extract.py <farmflow raw dir> <out dir>"""
import socket
import sys
from multiprocessing import Pool
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd

IDLE, ACTIVE = 120.0, 60.0
SERV = {1883: "mqtt", 1880: "nodered", 5683: "coap", 80: "http", 443: "https", 53: "dns", 21: "ftp",
        22: "ssh", 23: "telnet", 123: "ntp", 67: "dhcp", 68: "dhcp", 5353: "mdns", 1900: "ssdp"}


def service(port):
    if port is None:
        return "none"
    return SERV.get(port, "low" if port < 1024 else "high")


def mac(b):
    return ":".join(f"{x:02x}" for x in b)


def reader(f):
    head = f.read(4); f.seek(0)
    return dpkt.pcapng.Reader(f) if head == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)


class Flow:
    __slots__ = ("t0", "t1", "proto", "fwd", "smac", "dmac", "sip", "dip", "sport", "dport", "n", "b", "pay",
                 "ts", "ttl", "flags", "win", "arp_req", "arp_rep", "fin", "done")

    def __init__(self, t, proto, fwd, smac, dmac, sip, dip, sport, dport):
        self.t0 = self.t1 = t
        self.proto, self.fwd, self.smac, self.dmac = proto, fwd, smac, dmac
        self.sip, self.dip, self.sport, self.dport = sip, dip, sport, dport
        self.n = [0, 0]; self.b = [0, 0]; self.pay = ([], []); self.ts = ([], []); self.ttl = []
        self.flags = dict(syn=0, fin=0, rst=0, psh=0, ack=0, urg=0); self.win = [None, None]
        self.arp_req = self.arp_rep = 0; self.fin = [False, False]; self.done = False


def parse(buf):
    """-> (proto, src_ep, dst_ep, smac, dmac, length, payload_len, ttl, tcp or None, arp or None)"""
    eth = dpkt.ethernet.Ethernet(buf)
    smac, dmac = mac(eth.src), mac(eth.dst)
    d = eth.data
    if isinstance(d, dpkt.arp.ARP):
        return "arp", (smac, None), (dmac, None), smac, dmac, len(buf), 0, None, None, d
    if isinstance(d, dpkt.ip.IP):
        sip, dip = socket.inet_ntoa(d.src), socket.inet_ntoa(d.dst)
        l4 = d.data
        if isinstance(l4, dpkt.tcp.TCP):
            return "tcp", (sip, l4.sport), (dip, l4.dport), smac, dmac, len(buf), len(l4.data), d.ttl, l4, None
        if isinstance(l4, dpkt.udp.UDP):
            return "udp", (sip, l4.sport), (dip, l4.dport), smac, dmac, len(buf), len(l4.data), d.ttl, None, None
        if isinstance(l4, dpkt.icmp.ICMP):
            return "icmp", (sip, None), (dip, None), smac, dmac, len(buf), len(bytes(l4.data)), d.ttl, None, None
        return f"ip{d.p}", (sip, None), (dip, None), smac, dmac, len(buf), 0, d.ttl, None, None
    return "other", (smac, None), (dmac, None), smac, dmac, len(buf), 0, None, None, None


def stats(v):
    if not v:
        return 0.0, 0.0, 0.0, 0.0
    a = np.asarray(v, dtype=float)
    return a.min(), a.max(), a.mean(), a.std()


def record(f):
    r = dict(t_start=f.t0, t_end=f.t1, proto=f.proto, src_mac=f.smac, dst_mac=f.dmac, src=f.sip, dst=f.dip,
             src_port=f.sport, dst_port=f.dport, service=service(f.dport if f.proto in ("tcp", "udp") else None),
             duration=f.t1 - f.t0, fwd_pkts=f.n[0], bwd_pkts=f.n[1], fwd_bytes=f.b[0], bwd_bytes=f.b[1],
             arp_req=f.arp_req, arp_rep=f.arp_rep, ttl_fwd_mean=float(np.mean(f.ttl)) if f.ttl else 0.0,
             fwd_init_win=f.win[0] or 0, bwd_init_win=f.win[1] or 0)
    for d, nm in ((0, "fwd"), (1, "bwd")):
        r[f"{nm}_pay_min"], r[f"{nm}_pay_max"], r[f"{nm}_pay_mean"], r[f"{nm}_pay_std"] = stats(f.pay[d])
        r[f"{nm}_iat_min"], r[f"{nm}_iat_max"], r[f"{nm}_iat_mean"], r[f"{nm}_iat_std"] = stats(np.diff(f.ts[d]).tolist() if len(f.ts[d]) > 1 else [])
    allts = sorted(f.ts[0] + f.ts[1])
    r["iat_min"], r["iat_max"], r["iat_mean"], r["iat_std"] = stats(np.diff(allts).tolist() if len(allts) > 1 else [])
    for k, v in f.flags.items():
        r[f"flag_{k}"] = v
    dur = max(r["duration"], 1e-6)
    r["pkts_per_s"] = (f.n[0] + f.n[1]) / dur
    r["bytes_per_s"] = (f.b[0] + f.b[1]) / dur
    r["down_up_ratio"] = f.n[1] / max(f.n[0], 1)
    return r


def extract_folder(args):
    folder, month, cls = args
    files = sorted(list(folder.glob("*.pcap")) + list(folder.glob("*.pcapng")))
    active, out = {}, []

    def close(k):
        out.append(record(active.pop(k)))

    last_sweep = None
    for fp in files:
        with open(fp, "rb") as fh:
            try:
                rd = reader(fh)
            except Exception:
                continue
            for t, buf in rd:
                try:
                    proto, se, de, smac, dmac, ln, pl, ttl, tcp, arp = parse(buf)
                except Exception:
                    continue
                key = (proto,) + tuple(sorted([se, de], key=str))
                f = active.get(key)
                if f is not None and (t - f.t1 > IDLE or t - f.t0 > ACTIVE or f.done):
                    close(key); f = None
                if f is None:
                    f = active[key] = Flow(t, proto, se, smac, dmac, se[0], de[0], se[1], de[1])
                d = 0 if se == f.fwd else 1
                f.t1 = t; f.n[d] += 1; f.b[d] += ln; f.pay[d].append(pl); f.ts[d].append(t)
                if ttl is not None and d == 0:
                    f.ttl.append(ttl)
                if arp is not None:
                    f.arp_req += arp.op == 1; f.arp_rep += arp.op == 2
                if tcp is not None:
                    fl = tcp.flags
                    f.flags["syn"] += bool(fl & dpkt.tcp.TH_SYN); f.flags["fin"] += bool(fl & dpkt.tcp.TH_FIN)
                    f.flags["rst"] += bool(fl & dpkt.tcp.TH_RST); f.flags["psh"] += bool(fl & dpkt.tcp.TH_PUSH)
                    f.flags["ack"] += bool(fl & dpkt.tcp.TH_ACK); f.flags["urg"] += bool(fl & dpkt.tcp.TH_URG)
                    if f.win[d] is None:
                        f.win[d] = tcp.win
                    if fl & dpkt.tcp.TH_FIN:
                        f.fin[d] = True
                    if (fl & dpkt.tcp.TH_RST) or all(f.fin):
                        f.done = True
                if last_sweep is None or t - last_sweep > 10:
                    for k in [k for k, v in active.items() if t - v.t1 > IDLE]:
                        close(k)
                    last_sweep = t
    for k in list(active):
        close(k)
    df = pd.DataFrame(out)
    df["capture_class"], df["month"] = cls, month
    return df


if __name__ == "__main__":
    raw, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(d, d.parent.name, d.name) for d in sorted((raw / "Captures").glob("*/*")) if d.is_dir()]
    with Pool(min(12, len(jobs))) as pool:
        parts = pool.map(extract_folder, sorted(jobs, key=lambda j: -sum(f.stat().st_size for f in j[0].iterdir())))
    df = pd.concat(parts, ignore_index=True)
    df.to_pickle(outdir / "flows.pkl")
    print(df.groupby(["month", "capture_class"]).size().to_string())
    print("total flows", len(df))
