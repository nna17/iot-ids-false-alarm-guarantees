"""Farm-Flow flow labelling from capture context (documented rules, printed in the paper).

attack   : flows in an attack capture that match the capture's attacker signature (ATTACKERS below);
           ARP spoofing: ARP records from the spoofing MAC carrying ARP replies.
benign   : flows in Normal captures; and background flows in attack captures whose (source, protocol,
           service) triple occurs in the Normal captures and whose source is not an attacker of that capture.
collateral (excluded): background flows to the attacked server and service during an attack capture.
excluded : everything else (unmatched traffic in attack captures; the BotNet capture, whose attack
           traffic cannot be identified; host 192.168.1.5 high-port sessions, a possible control channel).

usage: python ff_label.py cache/farmflow"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

C = Path(sys.argv[1])
d = pd.read_pickle(C / "flows.pkl")

# (month, capture class) -> list of (src, proto or None, services or None); identified from per-capture
# originator profiles of each capture
ATTACKERS = {
    ("08_2022", "HTTP_Flood"): [("192.168.1.4", "tcp", {"nodered"})],
    ("09_2022", "HTTP_Flood"): [("192.168.1.15", "tcp", {"nodered"})],
    ("10_2022", "HTTP_Flood"): [("192.168.1.15", "tcp", {"http", "nodered"})],
    ("08_2022", "MQTT_Flood"): [("192.168.1.9", "tcp", {"mqtt"})],
    ("09_2022", "MQTT_Flood"): [("192.168.1.16", "tcp", {"mqtt", "low"})],
    ("10_2022", "MQTT_Flood"): [("192.168.1.25", "tcp", {"mqtt"})],
    ("08_2022", "TCP_Flood"): [("192.168.1.9", "tcp", {"low"})],
    ("10_2022", "TCP_Flood"): [("192.168.1.136", "tcp", {"low"})],
    ("08_2022", "UDP_Flood"): [("192.168.1.9", "udp", {"coap"})],
    ("09_2022", "UDP_Flood"): [("192.168.1.16", "udp", {"coap"})],
    ("10_2022", "UDP_Flood"): [("192.168.1.136", "udp", {"coap"})],
    ("08_2022", "ICMP_Flood"): [("192.168.1.20", "icmp", None)],
    ("09_2022", "ICMP_Flood"): [("192.168.1.16", "icmp", None)],
    ("10_2022", "ICMP_Flood"): [("192.168.1.25", "icmp", None)],      # the same capture also holds a TCP flood
    ("08_2022", "Port_Scanning"): [("192.168.1.20", None, None)],
    ("09_2022", "Port_Scanning"): [("192.168.1.16", None, None)],
    ("10_2022", "Port_Scanning"): [("192.168.1.17", None, None), ("192.168.1.18", None, None)],
}
SPOOF_MAC = "5c:ba:ef:e5:02:dd"
ATTACKER_HOSTS = {s for v in ATTACKERS.values() for s, _, _ in v}

d["label"] = "excluded"
d["reason"] = ""
normal = d.capture_class == "Normal"
d.loc[normal, "label"] = "benign"
triples = set(zip(d.loc[normal, "src"], d.loc[normal, "proto"], d.loc[normal, "service"]))

for (m, cls), g in d[~normal].groupby(["month", "capture_class"]):
    idx = g.index
    att = np.zeros(len(g), bool)
    hosts = set()
    if cls == "Arp_Spoofing":
        att = ((g.proto == "arp") & (g.src_mac == SPOOF_MAC) & (g.arp_rep > 0)).values
        hosts = {SPOOF_MAC}
    elif (m, cls) in ATTACKERS:
        for src, proto, serv in ATTACKERS[(m, cls)]:
            hosts.add(src)
            mk = g.src == src
            if proto:
                mk &= g.proto == proto
            if serv:
                mk &= g.service.isin(serv)
            att |= mk.values
    d.loc[idx[att], "label"] = cls
    if cls == "BotNet_DDOS":
        d.loc[idx, "reason"] = "botnet capture: attack traffic not identifiable"
        continue
    bg = ~att & ~g.src.isin(hosts | {SPOOF_MAC}).values & ~g.src_mac.isin({SPOOF_MAC}).values
    bg &= np.array([t in triples for t in zip(g.src, g.proto, g.service)])
    bg &= ~((g.src == "192.168.1.5") & (g.service == "high")).values
    # collateral: legitimate traffic to the attacked server and service during the attack is shaped by the attack
    # (e.g. connections refused during an HTTP flood); benign by source, attack-shaped by behaviour -> excluded
    targets = set(zip(g.dst[att], g.service[att]))
    coll = bg & np.array([t in targets for t in zip(g.dst, g.service)])
    d.loc[idx[coll], "label"] = "excluded"
    d.loc[idx[coll], "reason"] = "collateral"
    bg &= ~coll
    d.loc[idx[bg], "label"] = "benign"
    d.loc[idx[bg], "reason"] = "background"

d.to_pickle(C / "flows_labelled.pkl")
tab = d.groupby(["month", "capture_class", "label"]).size().unstack(fill_value=0)
print(tab.to_string())
print("\ntotals:", d.label.value_counts().to_dict())
print("collateral by month and capture:", d[d.reason == "collateral"].groupby(["month", "capture_class"]).size().to_dict())
print("benign by month and origin:", d[d.label == "benign"].groupby(["month", d.reason.replace("", "normal capture")]).size().to_dict())
