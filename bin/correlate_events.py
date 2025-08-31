#!/usr/bin/env python3
import sys, os, csv
import pandas as pd

def load_csv(p): 
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

def overlap(a0,a1,b0,b1,slop=0.5):
    return (a0 <= b1+slop) and (b0 <= a1+slop)

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: correlate_events.py PIEZO.csv AUDIO_EVENTS.csv INFRA20.csv [AUDIO_PULSES.csv]"); sys.exit(2)
    piezo = load_csv(sys.argv[1])
    audio = load_csv(sys.argv[2])
    infra = load_csv(sys.argv[3])
    pulses = load_csv(sys.argv[4]) if len(sys.argv)>4 else pd.DataFrame()

    out_rows=[]
    for _,pz in piezo.iterrows():
        s0,e0 = float(pz["start_s"]), float(pz["end_s"])
        # audio matches
        for _,au in audio.iterrows():
            s1,e1 = float(au["start_s"]), float(au["end_s"])
            if overlap(s0,e0,s1,e1,slop=0.5):
                out_rows.append({
                  "piezo_band": f"{pz['band_lo_hz']}-{pz['band_hi_hz']}",
                  "piezo_start": s0, "piezo_end": e0, "piezo_conf": pz["conf"],
                  "audio_type": au["type"], "audio_start": s1, "audio_end": e1, "audio_conf": au.get("conf",""),
                  "match":"AUDIO"
                })
        # pulse matches
        for _,pu in pulses.iterrows():
            s1,e1 = float(pu["start_s"]), float(pu["end_s"])
            if overlap(s0,e0,s1,e1,slop=0.5):
                out_rows.append({
                  "piezo_band": f"{pz['band_lo_hz']}-{pz['band_hi_hz']}",
                  "piezo_start": s0, "piezo_end": e0, "piezo_conf": pz["conf"],
                  "audio_type": f"PULSE_{pu['band']}", "audio_start": s1, "audio_end": e1, "audio_conf": pu.get("autocorr_prom_db",""),
                  "match":"PULSE"
                })
        # infra20 matches (treat rows as point/short intervals)
        if not infra.empty:
            for _,ir in infra.iterrows():
                s1,e1 = float(ir.get("start_s",ir.get("t_s",0))), float(ir.get("end_s",ir.get("t_s",0)))
                if overlap(s0,e0,s1,e1,slop=0.5):
                    out_rows.append({
                      "piezo_band": f"{pz['band_lo_hz']}-{pz['band_hi_hz']}",
                      "piezo_start": s0, "piezo_end": e0, "piezo_conf": pz["conf"],
                      "audio_type": "INFRA20", "audio_start": s1, "audio_end": e1, "audio_conf": ir.get("mag",""),
                      "match":"INFRA20"
                    })

    df = pd.DataFrame(out_rows)
    out = os.path.join(os.path.dirname(sys.argv[1]), "correlations.csv")
    df.to_csv(out, index=False)
    print(f"[corr] -> {out} ({len(df)} matches)")

