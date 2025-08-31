#!/usr/bin/env python3
import sys, os, json, math
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, welch, get_window
import pandas as pd

CFG = json.load(open("/opt/audio-system/config.json"))
FS = int(CFG.get("fs", 48000))
CAL = CFG.get("calibration", {})  # optional per-channel offsets

# --- params ---
HOP_S = 0.5
WIN_S = 1.0
MIN_EVENT_S = 5.0
GAP_TOL_S = 0.5
BANDS = {"LOW": (80,250), "MID": (250,2000), "HIGH": (2000,8000)}

def butter_bp(lo,hi,fs,order=4):
    from scipy.signal import butter
    b,a = butter(order,[lo/(fs/2),hi/(fs/2)],btype='band'); return b,a

def rms(x): return float(np.sqrt(np.mean(x*x)+1e-18))

def spec_feats(x, fs):
    # Welch PSD
    nper = int(0.5*fs); win = get_window('hann', nper)
    f, pxx = welch(x, fs=fs, window=win, nperseg=nper, noverlap=nper//2)
    pxx += 1e-18
    total = float(np.sum(pxx))
    # spectral centroid
    sc = float(np.sum(f*pxx)/total)
    # flatness
    sf = float(np.exp(np.mean(np.log(pxx))) / (np.mean(pxx)))
    # band energies
    ratios = {}
    for k,(lo,hi) in BANDS.items():
        m = (f>=lo)&(f<=hi)
        ratios[k] = float(np.sum(pxx[m]) / total)
    return sc, sf, ratios

def dbfs(x):
    # reference full-scale sine = 0 dBFS
    return 20*np.log10(rms(x)+1e-12)

def dbspl(ch, dbfs_val):
    # if calibrated: dBSPL = dBFS + offset[ch]
    off =  CAL.get("dbfs_to_spl", {}).get(str(ch), None)
    return (dbfs_val + float(off)) if off is not None else None

def analyze_channel(sig, fs):
    hop = int(HOP_S*fs); win = int(WIN_S*fs)
    feats = []
    times = []
    for i in range(0, len(sig)-win+1, hop):
        seg = sig[i:i+win]
        sc, sf, ratios = spec_feats(seg, fs)
        feats.append((dbfs(seg), sc, sf, ratios["LOW"], ratios["MID"], ratios["HIGH"]))
        times.append(i/fs)
    feats = np.array([[a,b,c,d,e,f] for (a,b,c,d,e,f) in feats]) if feats else np.zeros((0,6))
    if feats.shape[0]==0: return [], []
    # “appliance-likeness”: sustained high level, high flatness, stable centroid/ratios
    lvl = feats[:,0]; sc = feats[:,1]; sflat = feats[:,2]
    lowr, midr, highr = feats[:,3], feats[:,4], feats[:,5]

    # stationarity = low variance over short windows
    k = max(1, int(4))  # ~2 s
    def mov_var(v):
        # simple rolling variance
        m = np.convolve(v, np.ones(k)/k, mode='same')
        mv = np.convolve((v-m)**2, np.ones(k)/k, mode='same')
        return mv
    stab = 1.0 / (1e-6 + mov_var(sc) + mov_var(midr) + mov_var(sflat))  # higher = more stable

    # score: higher when loud, flat (noise-like), and stable over time
    # normalize pieces
    lvl_n = np.clip((lvl - np.median(lvl)) / (np.std(lvl)+1e-6), -1, 4)
    flat_n = np.clip((sflat - 0.4)/0.3, 0, 1)            # >~0.4 flat
    stab_n = np.clip(stab/np.percentile(stab,90), 0, 1)
    score = 0.5*lvl_n + 0.3*flat_n + 0.2*stab_n

    # adaptive threshold
    thr = np.percentile(score, 75)  # upper quartile
    on = (score >= thr).astype(np.int8)

    # merge into events
    events=[]
    i=0; gap_tol=int(GAP_TOL_S/HOP_S); min_bins=int(MIN_EVENT_S/HOP_S)
    while i < len(on):
        while i<len(on) and on[i]==0: i+=1
        if i>=len(on): break
        s=i; g=0; j=i
        while j < len(on):
            if on[j]==1: g=0
            else:
                g+=1
                if g>gap_tol: break
            j+=1
        e=j-g
        if (e - s) >= min_bins:
            t0 = times[s]; t1 = times[e-1] + WIN_S
            # aggregate features over [s,e)
            idx = slice(s, e)
            avg_dbfs = float(np.mean(lvl[idx]))
            avg_flat = float(np.mean(sflat[idx]))
            avg_sc   = float(np.mean(sc[idx]))
            avg_low  = float(np.mean(lowr[idx])); avg_mid=float(np.mean(midr[idx])); avg_high=float(np.mean(highr[idx]))
            conf = float(np.clip(0.5*flat_n[idx].mean() + 0.5*stab_n[idx].mean(), 0, 1))
            events.append({
                "start_s": round(t0,2), "end_s": round(t1,2),
                "dbfs": round(avg_dbfs,1),
                "flatness": round(avg_flat,3),
                "centroid_hz": round(avg_sc,1),
                "low_ratio": round(avg_low,3), "mid_ratio": round(avg_mid,3), "high_ratio": round(avg_high,3),
                "conf": round(conf,3)
            })
        i = j
    return events, feats

