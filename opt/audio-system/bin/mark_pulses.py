#!/usr/bin/env python3
import sys, os, json, math
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, hilbert, stft
from scipy.ndimage import uniform_filter1d

# ---------------- Config ----------------
BANDS = {
    "INFRA":  (5, 80),
    "MID":    (100, 800),
    "HF":     (8000, 18000)   # tighten to (8000,13000) if that's your target
}
SMOOTH_SEC = 0.2             # envelope smoothing window (s)
ON_K = 4.0                   # threshold = median + K * MAD
MIN_PULSE_SEC = 0.15         # min on-burst duration
MIN_RUN_SEC = 1.5            # min total train length to report
MIN_PULSES = 3               # minimum number of pulses in a train
MAX_GAP_SEC = 0.7            # max off gap allowed inside a train
AC_MIN_PERIOD_SEC = 0.2      # search periods >= this
AC_MAX_PERIOD_SEC = 20.0     # and <= this
# ---------------------------------------

def butter_bp(f1,f2,fs,order=4):
    from scipy.signal import butter
    b,a = butter(order, [f1/(fs/2), f2/(fs/2)], btype='band')
    return b,a

def robust_stats(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    return med, mad

def envelope(sig, fs, band):
    b,a = butter_bp(band[0], band[1], fs, order=4)
    z = filtfilt(b,a,sig)
    env = np.abs(hilbert(z))
    # smooth
    win = max(1, int(SMOOTH_SEC*fs))
    env_s = uniform_filter1d(env, size=win)
    return env_s, z

def binarize(env, fs):
    med, mad = robust_stats(env)
    thr = med + ON_K*mad
    on = (env >= thr).astype(np.int8)
    # remove very short spikes
    min_len = int(MIN_PULSE_SEC*fs)
    i = 0
    while i < len(on):
        if on[i]==1:
            j=i
            while j < len(on) and on[j]==1:
                j+=1
            if (j-i) < min_len:
                on[i:j] = 0
            i = j
        else:
            i += 1
    return on, float(thr)

def extract_trains(on, fs):
    # Merge on/off episodes into trains allowing small off gaps
    max_gap = int(MAX_GAP_SEC*fs)
    trains = []
    i=0
    n=len(on)
    while i<n:
        # skip zeros
        while i<n and on[i]==0: i+=1
        if i>=n: break
        s=i; last_one=i
        i+=1
        gap=0
        while i<n:
            if on[i]==1:
                last_one=i
                gap=0
            else:
                gap+=1
                if gap>max_gap:
                    break
            i+=1
        e=last_one+1
        if (e-s) >= int(MIN_RUN_SEC*fs):
            trains.append((s,e))
    return trains

def pulses_from_on(on, fs, s, e):
    # return pulse boundaries within [s,e)
    # A pulse = contiguous ones, separated by zeros
    pulses=[]
    i=s
    while i<e:
        while i<e and on[i]==0: i+=1
        if i>=e: break
        p0=i
        while i<e and on[i]==1: i+=1
        p1=i
        dur = (p1-p0)/fs
        if dur>=MIN_PULSE_SEC:
            pulses.append((p0,p1))
    return pulses

def autocorr_period(e, fs, pmin=0.2, pmax=20.0):
    # normalized autocorrelation peak in [pmin,pmax]
    n=len(e)
    if n<3:
        return None, None
    e = (e - np.mean(e))
    if np.allclose(e,0.0): return None, None
    ac = np.correlate(e,e,mode='full')[n-1:]
    ac /= (ac[0]+1e-18)
    lmin = int(pmin*fs); lmax = min(len(ac)-1, int(pmax*fs))
    if lmax <= lmin+1: return None, None
    seg = ac[lmin:lmax]
    k = int(np.argmax(seg))
    lag = lmin + k
    peak = float(seg[k])
    # local baseline ~ median of window
    base = float(np.median(seg))
    prom_db = 20*np.log10((peak+1e-6)/(base+1e-6))
    return lag/fs, prom_db

def carrier_estimate(z, fs, band, s, e):
    # use STFT to estimate dominant frequency within [s,e)
    nper=2048; nover=1024
    f, t, Z = stft(z[s:e], fs=fs, nperseg=nper, noverlap=nover, window='hann', boundary=None, padded=False)
    mag = np.abs(Z)+1e-12
    if mag.size==0: return ""
    fmask = (f>=band[0]) & (f<=band[1])
    if not np.any(fmask): return ""
    bandf = f[fmask]
    bandm = mag[fmask,:]
    k = int(np.argmax(np.mean(bandm, axis=1)))
    return round(float(bandf[k]),1)

def snr_proxy(env, onmask):
    # ratio of rms in on vs off
    on = env[onmask>0]
    off = env[onmask==0]
    if len(on)<10 or len(off)<10:
        return 0.0
    s = float(np.sqrt(np.mean(on*on)) / (np.sqrt(np.mean(off*off))+1e-12))
    return round(20*np.log10(s+1e-12),1)

def analyze_band(sig, fs, name, band):
    env, z = envelope(sig, fs, band)
    on, thr = binarize(env, fs)
    trains = extract_trains(on, fs)
    rows=[]
    for (s,e) in trains:
        pulses = pulses_from_on(on, fs, s, e)
        if len(pulses) < MIN_PULSES:
            continue
        # IOIs by leading edges
        onsets = [p[0]/fs for p in pulses]
        iois = np.diff(onsets)
        if len(iois)==0: continue
        period = float(np.mean(iois))
        std = float(np.std(iois))
        cv = float(std / (period+1e-12))
        duty = float(np.mean([(p1-p0)/fs for p0,p1 in pulses])) / max(period,1e-9)
        # refine with autocorr on envelope segment
        seg_env = env[s:e]
        estP, prom_db = autocorr_period(seg_env, fs, pmin=AC_MIN_PERIOD_SEC, pmax=AC_MAX_PERIOD_SEC)
        if estP is not None:
            period = estP
        # confidence: blend autocorr prominence + regularity
        conf = max(0.05, min(1.0, 0.5*max(0.0, (prom_db-3.0)/10.0) + 0.5*max(0.0, (0.6 - cv)/0.6)))
        # carrier
        car = carrier_estimate(z, fs, band, s, e)
        snr = snr_proxy(env[s:e], on[s:e])
        rows.append({
            "band": name,
            "start_s": round(s/fs,2),
            "end_s": round(e/fs,2),
            "period_s": round(period,3),
            "std_s": round(std,3),
            "cv": round(cv,3),
            "duty_pct": round(100.0*min(max(duty,0.0),1.0),1),
            "carrier_hz": car,
            "autocorr_prom_db": round(0.0 if prom_db is None else prom_db,1),
            "snr_db": snr,
            "notes": "regular" if cv<=0.2 else ("semi-irregular" if cv<=0.5 else "irregular")
        })
    return rows

def main(path):
    y, fs = sf.read(path)
    if y.ndim>1: y=y[:,0]
    all_rows=[]
    for name, band in BANDS.items():
        try:
            rows = analyze_band(y, fs, name, band)
            all_rows.extend(rows)
        except Exception as e:
            # be quiet but keep going for other bands
            pass
    # sort
    all_rows.sort(key=lambda r: (r["start_s"], r["band"]))

    stem = os.path.splitext(path)[0]
    csv_path = stem + "_pulses.csv"
    json_path = stem + "_pulses.json"
    import pandas as pd
    cols = ["band","start_s","end_s","period_s","std_s","cv","duty_pct","carrier_hz","autocorr_prom_db","snr_db","notes"]
    pd.DataFrame(all_rows, columns=cols).to_csv(csv_path, index=False)

    summary = {
        "file": os.path.basename(path),
        "counts": {b: sum(1 for r in all_rows if r["band"]==b) for b in BANDS.keys()},
        "total_time_s": {b: round(sum(r["end_s"]-r["start_s"] for r in all_rows if r["band"]==b),2) for b in BANDS.keys()}
    }
    with open(json_path,"w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[pulses] {path} -> {csv_path} {summary['counts']}")
    return 0

if __name__ == "__main__":
    if len(sys.argv)!=2:
        print("usage: mark_pulses.py /path/to/<stem>_beam_clean.flac"); sys.exit(2)
    sys.exit(main(sys.argv[1]))

