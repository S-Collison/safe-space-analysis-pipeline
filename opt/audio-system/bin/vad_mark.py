#!/usr/bin/env python3
import sys, os, json, math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, lfilter
import webrtcvad
import pandas as pd

MIN_DUR_S = 0.50      # min event duration
MIN_START_S = 0.10    # min voiced before starting an event
GAP_TOL_S  = 0.25     # max unvoiced gap allowed within an event
VAD_MODE   = 2        # 0..3 (3=most aggressive)

def butter_band(f1, f2, fs, order=4):
    from scipy.signal import butter
    b,a = butter(order, [f1/(fs/2), f2/(fs/2)], btype='band')
    return b,a
def rms(x): return float(np.sqrt(np.mean(x*x + 1e-18)))

def to_int16(x):
    m = np.max(np.abs(x))+1e-12
    y = np.clip(x/m, -1.0, 1.0)
    return (y * 32767.0).astype(np.int16)

def run_vad(wav_path):
    y, fs = sf.read(wav_path)
    if y.ndim > 1: y = y[:,0]
    # resample to 16 kHz (WebRTC requirement)
    if fs != 16000:
        g = math.gcd(16000, fs)
        up = 16000 // g; down = fs // g
        y = resample_poly(y, up, down)
        fs = 16000

    vad = webrtcvad.Vad(VAD_MODE)
    frame_dur = 0.02                  # 20 ms
    frame_len = int(fs*frame_dur)     # 320 samples
    hop = frame_len                   # non-overlapping

    # pad to multiple of frame_len
    trim = len(y) % frame_len
    if trim != 0: y = np.pad(y, (0, frame_len - trim))

    # int16 PCM bytes for WebRTC
    sig_i16 = to_int16(y).tobytes()

    # binary decisions per frame
    decisions = []
    for i in range(0, len(y), hop):
        frame = sig_i16[2*i:2*(i+frame_len)]
        voiced = vad.is_speech(frame, fs)
        decisions.append(1 if voiced else 0)
    decisions = np.array(decisions, dtype=np.int8)

    # baseline RMS from non-voiced frames
    # compute on float frames
    frames = y.reshape((-1, frame_len))
    if np.any(decisions==0):
        baseline_rms = rms(frames[decisions==0].ravel())
    else:
        baseline_rms = rms(frames.ravel())  # fallback

    # speech-band ratio filter
    b_sp, a_sp = butter_band(300, 3400, fs)
    b_full, a_full = [np.array([1.0])], [np.array([1.0])]  # identity

    # hysteresis merge
    min_start = int(MIN_START_S/frame_dur)
    gap_tol   = int(GAP_TOL_S/frame_dur)
    min_dur   = int(MIN_DUR_S/frame_dur)

    events = []
    i = 0
    while i < len(decisions):
        # look for start
        if np.sum(decisions[i:i+min_start]) == min_start:
            s = i
            i += min_start
            gap = 0
            while i < len(decisions):
                if decisions[i]==1:
                    gap = 0
                else:
                    gap += 1
                    if gap > gap_tol:
                        break
                i += 1
            e = i - gap
            if (e - s) >= min_dur:
                # compute metrics over [s,e)
                seg = frames[s:e].ravel()
                voiced_frames = int(np.sum(decisions[s:e]))
                total_frames  = (e - s)
                conf = voiced_frames / max(1,total_frames)
                snr = 20.0*np.log10((rms(seg)+1e-9)/(baseline_rms+1e-12))
                sp = lfilter(b_sp, a_sp, seg)
                # total "full-band" energy ~ RMS^2; speech band similar
                speech_band_ratio = (np.mean(sp*sp)+1e-12) / (np.mean(seg*seg)+1e-12)
                start_t = s*frame_dur
                end_t   = e*frame_dur
                events.append({
                    "start_s": round(start_t,2),
                    "end_s": round(end_t,2),
                    "conf": round(conf,3),
                    "voiced_pct": round(100.0*conf,1),
                    "snr_db": round(snr,1),
                    "speech_band_ratio": round(speech_band_ratio,3)
                })
        else:
            i += 1

    # write outputs
    stem = os.path.splitext(wav_path)[0]
    csv_path = stem + "_vad.csv"
    json_path = stem + "_vad.json"
    df = pd.DataFrame(events, columns=["start_s","end_s","conf","voiced_pct","snr_db","speech_band_ratio"])
    df.to_csv(csv_path, index=False)

    summary = {
        "file": os.path.basename(wav_path),
        "fs": fs,
        "frame_ms": int(frame_dur*1000),
        "mode": VAD_MODE,
        "events": len(events),
        "voiced_time_s": round(sum(ev["end_s"]-ev["start_s"] for ev in events),2),
        "baseline_rms": baseline_rms
    }
    with open(json_path,"w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[vad] {wav_path} -> {csv_path} ({len(events)} events)")
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: vad_mark.py /path/to/<stem>_beam_clean.flac")
        sys.exit(2)
    sys.exit(run_vad(sys.argv[1]))

