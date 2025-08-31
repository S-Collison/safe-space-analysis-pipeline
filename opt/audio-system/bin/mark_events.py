#!/usr/bin/env python3
import sys, os, json, math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, lfilter, stft, welch, get_window
import webrtcvad
import pandas as pd

# ---------------- Config (tune if needed) ----------------
VAD_MODE = 2               # 0..3 (3 most aggressive)
FRAME_MS = 20              # VAD frame
MIN_VOICE_DUR = 0.50       # s (voice event min length)
MIN_VOICE_START = 0.10     # s voiced to open event
VOICE_GAP_TOL = 0.25       # s unvoiced allowed within event

HF_BAND = (7000, 18000)    # Hz for harassment high tones
HF_MIN_DUR = 2.0           # s min duration
HF_PEAK_DB = 10.0          # dB above local median to count as peak
HF_MAX_HZ_JITTER = 150.0   # Hz allowed drift inside one event

SPEECH_BAND = (300, 3400)  # for ratios
HPF_LISTEN = 120           # Hz (for monitoring features only)
# ---------------------------------------------------------

def butter_band(f1, f2, fs, order=4):
    from scipy.signal import butter
    b,a = butter(order, [f1/(fs/2), f2/(fs/2)], btype='band')
    return b,a

def butter_high(f, fs, order=4):
    from scipy.signal import butter
    b,a = butter(order, f/(fs/2), btype='high')
    return b,a

def rms(x): return float(np.sqrt(np.mean(x*x + 1e-18)))

def spectral_flatness(pxx):
    # pxx > 0
    geo = np.exp(np.mean(np.log(pxx + 1e-18)))
    ari = np.mean(pxx + 1e-18)
    return float(geo / (ari + 1e-18))

def resample16k(y, fs):
    if fs == 16000: return y, fs
    g = math.gcd(16000, fs)
    up = 16000 // g; down = fs // g
    return resample_poly(y, up, down), 16000

def to_int16(x):
    m = np.max(np.abs(x))+1e-12
    y = np.clip(x/m, -1.0, 1.0)
    return (y * 32767.0).astype(np.int16)

def detect_voice(y, fs):
    # WebRTC VAD on 16k
    y16, fs16 = resample16k(y, fs)
    vad = webrtcvad.Vad(VAD_MODE)
    frame = int(FRAME_MS*fs16/1000)
    if len(y16) % frame != 0:
        y16 = np.pad(y16, (0, frame - (len(y16)%frame)))
    sig_i16 = to_int16(y16).tobytes()
    frames = y16.reshape((-1, frame))
    decisions = []
    for i in range(frames.shape[0]):
        chunk = sig_i16[2*i*frame:2*(i+1)*frame]
        decisions.append(1 if vad.is_speech(chunk, fs16) else 0)
    decisions = np.array(decisions, dtype=np.int8)
    # Baseline RMS on non-voice frames (in 16k space)
    baseline = rms(frames[decisions==0].ravel()) if np.any(decisions==0) else rms(frames.ravel())

    # Merge with hysteresis
    start_need = int(MIN_VOICE_START / (FRAME_MS/1000))
    gap_tol = int(VOICE_GAP_TOL / (FRAME_MS/1000))
    min_dur = int(MIN_VOICE_DUR / (FRAME_MS/1000))

    events = []
    i=0
    while i < len(decisions):
        if np.sum(decisions[i:i+start_need]) == start_need:
            s=i; i+=start_need; gap=0
            while i < len(decisions):
                if decisions[i]==1: gap=0
                else:
                    gap+=1
                    if gap > gap_tol: break
                i+=1
            e = i-gap
            if (e - s) >= min_dur:
                seg = frames[s:e].ravel()
                voiced_frames = int(np.sum(decisions[s:e] == 1))
                total_frames = (e - s)
                conf = voiced_frames / max(1,total_frames)
                snr = 20*np.log10((rms(seg)+1e-9)/(baseline+1e-12))
                # speech-band ratio
                b_sp, a_sp = butter_band(*SPEECH_BAND, fs16)
                sp = lfilter(b_sp, a_sp, seg)
                sbr = (np.mean(sp*sp)+1e-12)/(np.mean(seg*seg)+1e-12)
                events.append({
                    "type":"VOICE",
                    "start_s": round(s*(FRAME_MS/1000),2),
                    "end_s":   round(e*(FRAME_MS/1000),2),
                    "conf": round(conf,3),
                    "band_lo_hz": SPEECH_BAND[0],
                    "band_hi_hz": SPEECH_BAND[1],
                    "peak_freq_hz": "",
                    "snr_db": round(float(snr),1),
                    "stability": "",               # N/A
                    "speech_band_ratio": round(float(sbr),3),
                    "notes": ""
                })
        else:
            i+=1
    return events

def detect_hf_tones(y, fs):
    # STFT in HF band to find narrow, stable tones
    nper = 2048; nover = 1024
    f, t, Z = stft(y, fs=fs, nperseg=nper, noverlap=nover, window='hann', boundary=None, padded=False)
    mag = np.abs(Z)+1e-12
    band = (f>=HF_BAND[0]) & (f<=HF_BAND[1])
    if not np.any(band): return []

    band_f = f[band]
    band_mag = mag[band,:]
    # For each time frame find top bin & baseline
    peaks = []
    for ti in range(band_mag.shape[1]):
        spec_db = 20*np.log10(band_mag[:,ti])
        base = np.median(spec_db)
        k = int(np.argmax(spec_db))
        pk = spec_db[k] - base
        if pk >= HF_PEAK_DB:
            peaks.append((t[ti], float(band_f[k]), float(pk)))
    if not peaks: return []

    # Group into events allowing small frequency jitter
    events = []
    t0, f0, p0 = peaks[0]; t1 = t0
    freqs = [f0]; snrs = [p0]
    for tt, ff, pk in peaks[1:]:
        if (tt - t1) <= 0.5 and abs(ff - np.mean(freqs)) <= HF_MAX_HZ_JITTER:
            t1 = tt; freqs.append(ff); snrs.append(pk)
        else:
            if (t1 - t0) >= HF_MIN_DUR:
                fmean = float(np.mean(freqs)); fstd = float(np.std(freqs))
                conf = min(1.0, (np.mean(snrs)-HF_PEAK_DB)/10.0 + max(0, (HF_MAX_HZ_JITTER - fstd)/HF_MAX_HZ_JITTER))
                events.append({
                    "type":"HF_TONE",
                    "start_s": round(float(t0),2),
                    "end_s":   round(float(t1),2),
                    "conf": round(max(0.05, conf),3),
                    "band_lo_hz": HF_BAND[0],
                    "band_hi_hz": HF_BAND[1],
                    "peak_freq_hz": round(fmean,1),
                    "snr_db": round(float(np.mean(snrs)),1),
                    "stability": round(float(fstd),1),   # Hz stddev across event (lower = more stable)
                    "speech_band_ratio": "",
                    "notes": ""
                })
            t0, f0, p0 = tt, ff, pk
            t1 = tt; freqs = [ff]; snrs = [pk]
    if (t1 - t0) >= HF_MIN_DUR:
        fmean = float(np.mean(freqs)); fstd = float(np.std(freqs))
        conf = min(1.0, (np.mean(snrs)-HF_PEAK_DB)/10.0 + max(0, (HF_MAX_HZ_JITTER - fstd)/HF_MAX_HZ_JITTER))
        events.append({
            "type":"HF_TONE",
            "start_s": round(float(t0),2),
            "end_s":   round(float(t1),2),
            "conf": round(max(0.05, conf),3),
            "band_lo_hz": HF_BAND[0],
            "band_hi_hz": HF_BAND[1],
            "peak_freq_hz": round(fmean,1),
            "snr_db": round(float(np.mean(snrs)),1),
            "stability": round(float(fstd),1),
            "speech_band_ratio": "",
            "notes": ""
        })
    return events


def main(path):
    y, fs = sf.read(path)
    if y.ndim > 1: y = y[:,0]
    # High-pass for numerical stability in some metrics (does not affect VOICE 16k path)
    b_h, a_h = butter_high(HPF_LISTEN, fs)
    y_hp = lfilter(b_h, a_h, y)

    voice = detect_voice(y, fs)
    hf = detect_hf_tones(y_hp, fs)

    events = voice + hf
    # sort by start time
    events.sort(key=lambda e: e["start_s"])

    # Write CSV + JSON summary
    stem = os.path.splitext(path)[0]
    csv_path = stem + "_events.csv"
    json_path = stem + "_events.json"
    cols = ["type","start_s","end_s","conf","band_lo_hz","band_hi_hz","peak_freq_hz","snr_db","stability","speech_band_ratio","notes"]
    pd.DataFrame(events, columns=cols).to_csv(csv_path, index=False)

    summary = {
        "file": os.path.basename(path),
        "fs": fs,
        "counts": {
            "VOICE": sum(1 for e in events if e["type"]=="VOICE"),
            "HF_TONE": sum(1 for e in events if e["type"]=="HF_TONE"),
        },
        "total_voiced_s": round(sum(e["end_s"]-e["start_s"] for e in events if e["type"]=="VOICE"),2),
        "total_hf_s": round(sum(e["end_s"]-e["start_s"] for e in events if e["type"]=="HF_TONE"),2),
    }
    with open(json_path,"w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[mark] {path} -> {csv_path} ({summary['counts']})")
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: mark_events.py /path/to/<stem>_beam_clean.flac")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))

