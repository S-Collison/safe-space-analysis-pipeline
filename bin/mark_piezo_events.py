#!/usr/bin/env python3
import os, sys, json, math, csv, numpy as np, soundfile as sf
from utils import env_band, dbfs, spec_flatness, goertzel_track

CFG = json.load(open(os.path.join(os.path.dirname(__file__),"../config.json")))
FS = int(CFG.get("fs", 48000))
BANDS = CFG["bands"]; RULES = CFG["event_rules"]; T20 = CFG["twenty_hz_track"]
RAW_DIR = CFG["io"]["raw_dir"]; LOG_DIR = CFG["io"]["log_dir"]; INDEX = CFG["io"]["index_csv"]

MIN_EVENT_S = RULES["min_event_s"]; GAP_TOL_S = RULES["gap_tol_s"]
P_AC_MIN = RULES["pulse_ac_min_period_s"]; P_AC_MAX = RULES["pulse_ac_max_period_s"]

def autocorr_period(env, fs, pmin, pmax):
    n = len(env); e = env - np.mean(env)
    if n < fs*0.5 or np.allclose(e,0): return None, 0.0
    ac = np.correlate(e, e, mode="full")[n-1:]
    ac /= (ac[0]+1e-18)
    lmin = int(pmin*fs); lmax = min(n-1,int(pmax*fs))
    if lmax <= lmin+1: return None, 0.0
    seg = ac[lmin:lmax]; k = int(np.argmax(seg)); lag = lmin + k
    base = float(np.median(seg)); peak = float(seg[k])
    prom_db = 20*np.log10((peak+1e-6)/(base+1e-6))
    return lag/fs, prom_db

def on_mask(env, k=4.0, min_on_s=0.2, fs=FS):
    med = float(np.median(env)); mad = float(np.median(np.abs(env - med)) + 1e-12)
    thr = med + k*mad
    on = (env >= thr).astype(np.int8)
    min_on = int(min_on_s*fs)
    i=0
    while i<len(on):
        if on[i]==1:
            j=i
            while j<len(on) and on[j]==1: j+=1
            if (j-i) < min_on: on[i:j]=0
            i=j
        else:
            i+=1
    return on, thr

def trains(on, fs, min_run_s=MIN_EVENT_S, gap_tol_s=GAP_TOL_S):
    gtol = int(gap_tol_s*fs); min_bins = int(min_run_s*fs)
    out=[]; n=len(on); i=0
    while i<n:
        while i<n and on[i]==0: i+=1
        if i>=n: break
        s=i; g=0; j=i
        while j<n:
            if on[j]==1: g=0
            else:
                g+=1
                if g>gtol: break
            j+=1
        e = j-g
        if (e - s) >= min_bins: out.append((s,e))
        i=j
    return out

def analyze(sig, fs, lo, hi):
    env, z = env_band(sig, fs, lo, hi)
    on, thr = on_mask(env, fs=fs)
    trs = trains(on, fs)
    rows=[]
    for s,e in trs:
        seg = z[s:e]; envseg = env[s:e]
        # pulse stats
        per, prom = autocorr_period(envseg, fs, P_AC_MIN, P_AC_MAX)
        per = per if per is not None else 0.0
        # duty and CV by zero-crossing of thresholded env
        # rough: use on-mask within [s,e]
        seg_on = on[s:e]
        # derive IOIs
        idx_on = np.where(np.diff(np.pad(seg_on, (1,0)))==1)[0]
        idx_off= np.where(np.diff(np.pad(seg_on, (1,0)))==-1)[0]
        if len(idx_off) < len(idx_on): idx_off = np.append(idx_off, len(seg_on))
        cycles = [(i0, i1) for i0,i1 in zip(idx_on, idx_off) if (i1-i0)>0]
        iois = np.diff([s]+[s+i0 for i0,_ in cycles]) / fs if len(cycles)>0 else []
        duty = np.mean([(i1-i0)/fs for i0,i1 in cycles]) / max(np.mean(iois),1e-9) if len(iois)>0 else 0.0
        cv = float(np.std(iois)/max(np.mean(iois),1e-9)) if len(iois)>1 else 1.0

        # features
        level_dbfs = dbfs(seg)
        flat = spec_flatness(seg, fs)
        # very crude SNR proxy
        on_env = envseg[seg_on>0]; off_env = envseg[seg_on==0]
        snr_db = 20*np.log10((np.sqrt(np.mean(on_env*on_env))+1e-9)/(np.sqrt(np.mean(off_env*off_env))+1e-9)) if len(on_env)>10 and len(off_env)>10 else 0.0

        # 20 Hz tracker over the same window
        t20_mag = goertzel_track(seg, fs, CFG["twenty_hz_track"]["freq_hz"], CFG["twenty_hz_track"]["bin_width_hz"])

        # confidence: periodicity (prominence) + regularity (cv) + SNR
        conf = max(0.05, min(1.0, 0.4*max(0,(prom-3)/10.0) + 0.3*max(0,(0.6 - cv)/0.6) + 0.3*max(0,(snr_db-3)/12.0)))

        rows.append({
          "start_s": round(s/fs,2),
          "end_s":   round(e/fs,2),
          "conf":    round(conf,3),
          "band_lo_hz": lo, "band_hi_hz": hi,
          "peak_freq_hz": "",               # optional: add STFT peak if needed
          "snr_db":  round(snr_db,1),
          "stability": round(1.0 - flat,3),# lower flatness => more tonal
          "dbfs": round(level_dbfs,1),
          "dbspl": "",                      # filled if calibrated externally
          "pulse_period_s": round(per,3),
          "pulse_cv": round(cv,3),
          "pulse_duty_pct": round(100.0*min(max(duty,0.0),1.0),1),
          "twenty_hz_mag": round(t20_mag,6)
        })
    return rows

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: mark_piezo_events.py /path/to/SEGMENT.wav <sensor_label>"); sys.exit(2)
    wav, label = sys.argv[1], sys.argv[2]
    x, fs = sf.read(wav, always_2d=True)
    # find sensor spec
    S = {s["label"]: s for s in CFG["sensors"]}
    assert label in S, f"unknown sensor {label}"
    ch = int(S[label]["channel"])
    sig = x[:, ch].astype(np.float64)
    rows=[]
    for name,(lo,hi) in BANDS.items():
        rows += analyze(sig, fs, lo, hi)
    # add dBSPL if calibration present
    off = S[label].get("cal_dBFS_to_SPL", None)
    if off is not None:
        for r in rows:
            r["dbspl"] = round(r["dbfs"] + float(off), 1)
    # write CSV
    base = os.path.splitext(os.path.basename(wav))[0]
    out = os.path.join(os.path.dirname(wav), f"{base}_piezo_{label}_events.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["start_s","end_s","conf","band_lo_hz","band_hi_hz","peak_freq_hz","snr_db","stability","dbfs","dbspl","pulse_period_s","pulse_cv","pulse_duty_pct","twenty_hz_mag"])
        w.writeheader(); w.writerows(rows)
    print(f"[piezo] {wav} -> {out} ({len(rows)} events)")

