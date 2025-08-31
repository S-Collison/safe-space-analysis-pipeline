#!/usr/bin/env python3
import sys, os, json, csv, datetime, subprocess
import numpy as np
import numpy.linalg as LA
import soundfile as sf
from scipy.signal import butter, lfilter, stft, istft, hilbert

CFG = json.load(open("/opt/audio-floor1/config.json"))
FS  = int(CFG.get("fs", 48000))
IO  = CFG.get("io", {})
RAW_DIR   = IO.get("raw_dir", "/data/audio_gf/raw")
LOG_DIR   = IO.get("log_dir", "/data/audio/logs")
INDEX_CSV = IO.get("index_csv", "/data/audio/logs/floor1_index.csv")

# --------- helpers ----------
def butter_hp(fc, fs=FS, order=4):
    from scipy.signal import butter
    b,a = butter(order, fc/(fs/2), btype='high')
    return b,a
def butter_bp(f1,f2,fs=FS,order=4):
    from scipy.signal import butter
    b,a = butter(order, [f1/(fs/2), f2/(fs/2)], btype='band')
    return b,a
def filt(b,a,x): return lfilter(b,a,x)
def rms(x): return float(np.sqrt(np.mean(x*x + 1e-18)))
def safe_write(path, data, fs=FS, subtype='PCM_24'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, data, fs, subtype=subtype)

def basepaths(infile):
    base = os.path.splitext(os.path.basename(infile))[0]
    indir = os.path.dirname(infile)
    return base, indir

def iso_from_name(name):
    try:
        dt = datetime.datetime.strptime(name[:13], "%Y-%m-%d_%H")
        return dt.isoformat()
    except Exception:
        return ""

# --------- beamforming (LCMV) for ceiling array ----------
def steering_vector(pts_xy, az_deg, freqs, c=343.0):
    th = np.deg2rad(az_deg)
    u  = np.array([np.cos(th), np.sin(th)])
    delays = (pts_xy @ u) / c
    return np.exp(-1j*2*np.pi*np.outer(delays, freqs))

def lcmv_weights(pts_xy, fs, n_fft, az_target, az_nulls, eps=1e-3):
    freqs = np.fft.rfftfreq(n_fft, 1/fs)
    M = pts_xy.shape[0]
    W = np.zeros((len(freqs), M), dtype=np.complex128)
    for fi, f in enumerate(freqs):
        if f == 0:
            W[fi,:] = 1.0/M
            continue
        sv_t = steering_vector(pts_xy, az_target, np.array([f]))[:,0]
        A = [sv_t]; g = [1.0]
        for az in az_nulls:
            sv_n = steering_vector(pts_xy, az, np.array([f]))[:,0]
            A.append(sv_n); g.append(0.0)
        A = np.stack(A, axis=1)
        R = np.eye(M)*eps
        Rinv = LA.inv(R)
        tmp  = LA.inv(A.conj().T @ Rinv @ A)
        W[fi,:] = Rinv @ A @ (tmp @ np.array(g))
    return freqs, W

def apply_lcmv(sig_list, fs, n_fft, W):
    # STFT each mic, then apply weights per-bin
    Zm = [stft(s, fs=fs, nperseg=n_fft, noverlap=n_fft//2, window='hann', boundary=None, padded=False)[2]
          for s in sig_list]  # each (F,T)
    F,T = Zm[0].shape
    M   = len(sig_list)
    X   = np.stack(Zm, axis=2)  # (F,T,M)
    Y   = np.zeros((F,T), dtype=np.complex128)
    for fi in range(F):
        w = W[fi,:].reshape((M,1))
        Y[fi,:] = (X[fi,:,:] @ w).ravel()
    _, y = istft(Y, fs=fs, nperseg=n_fft, noverlap=n_fft//2, window='hann',
                 input_onesided=True, boundary=False)
    return y

# --------- processors for each group ----------
def process_piezos(x, fs, base, indir, cfg):
    chs = cfg.get("channels", [])
    labels = cfg.get("labels", [])
    if not chs or len(chs) != len(labels): return {"piezo_channels": 0, "piezo_events": 0}

    hp_fc = int(cfg.get("hp_cut_hz", 200))
    tb_lo, tb_hi = cfg.get("tone_band_hz", [7000,18000])
    save_clean = bool(cfg.get("save_clean_copy", True))
    BHP, AHP  = butter_hp(hp_fc, fs)
    BB,  AB   = butter_bp(tb_lo, tb_hi, fs)
    total_events = 0

    for idx, lab in zip(chs, labels):
        if idx >= x.shape[1]: continue
        sig = x[:,idx].astype(np.float64)
        sig_hp = filt(BHP, AHP, sig)
        sig_bp = filt(BB, AB, sig_hp)

        # tone detection via STFT peaks (>= +10 dB above local median) with >=2 s persistence
        f,t,Z = stft(sig_bp, fs=fs, nperseg=2048, noverlap=1024, window='hann', boundary=None, padded=False)
        mag = np.abs(Z)+1e-12
        mask = (f>=tb_lo) & (f<=tb_hi)
        events = []
        if np.any(mask):
            band = mag[mask,:]
            peaks = []
            for ti in range(band.shape[1]):
                spec = 20*np.log10(band[:,ti])
                base = np.median(spec)
                idxs = np.where(spec >= base + 10)[0]
                for k in idxs:
                    peaks.append((t[ti], float(f[mask][k])))
            peaks.sort(key=lambda z: z[0])
            if peaks:
                t0, f0 = peaks[0]; t1 = t0
                for tt, ff in peaks[1:]:
                    if (tt - t1) <= 0.5 and abs(ff-f0) <= 150:
                        t1 = tt; f0 = 0.7*f0 + 0.3*ff
                    else:
                        if (t1 - t0) >= 2.0: events.append((t0, t1, f0))
                        t0, f0, t1 = tt, ff, tt
                if (t1 - t0) >= 2.0: events.append((t0, t1, f0))

        # write CSV per piezo
        csv_path = os.path.join(indir, f"{base}_piezo_{lab}_tones.csv")
        with open(csv_path, "w") as fh:
            fh.write("start_s,end_s,freq_hz\n")
            for s,e,fq in events:
                fh.write(f"{s:.2f},{e:.2f},{fq:.1f}\n")
        total_events += len(events)

        # optional cleaned copy (HPF only; contact mics are very LF-heavy)
        if save_clean:
            out = os.path.join(indir, f"{base}_piezo_{lab}_clean.wav")
            m = np.max(np.abs(sig_hp))+1e-12
            safe_write(out, 0.9*sig_hp/m, fs, 'PCM_24')

    return {"piezo_channels": len(chs), "piezo_events": total_events}

def process_ceiling_array(x, fs, base, indir, cfg):
    chs = cfg.get("channels", [])
    if len(chs) < 2: return {"ceiling_channels": 0, "beam_rms": 0.0}

    pts = np.array(cfg.get("mics_xy", []), dtype=float)
    if pts.shape[0] < len(chs): return {"ceiling_channels": 0, "beam_rms": 0.0}

    tgt   = float(cfg.get("target_az_deg", 0))
    nulls = [float(v) for v in cfg.get("null_az_deg", [])]
    nfft  = int(cfg.get("n_fft", 512))
    eps   = float(cfg.get("epsilon", 1e-3))
    hp_fc = int(cfg.get("hp_cut_hz", 120))
    save_beam  = bool(cfg.get("save_beam", True))
    save_clean = bool(cfg.get("save_clean_copy", True))

    # gather channels
    sigs = []
    for idx in chs:
        if idx < x.shape[1]:
            sigs.append(x[:,idx].astype(np.float64))
    if len(sigs) < 2: return {"ceiling_channels": 0, "beam_rms": 0.0}

    freqs, W = lcmv_weights(pts[:len(sigs),:], fs, nfft, tgt, nulls, eps)
    y = apply_lcmv(sigs, fs, nfft, W)

    # save beam & cleaned
    if save_beam:
        m = np.max(np.abs(y))+1e-12
        safe_write(os.path.join(indir, f"{base}_ceiling_beam.wav"), 0.9*y/m, fs, 'PCM_24')

    if save_clean:
        BHP, AHP = butter_hp(hp_fc, fs)
        y_hp = filt(BHP, AHP, y)
        tmp = os.path.join(indir, f"{base}_ceiling_clean.flac")
        # use ffmpeg arnndn if available
        def have_arnndn():
            try:
                out = subprocess.run(["ffmpeg","-filters"], capture_output=True, text=True)
                return "arnndn" in out.stdout
            except:
                return False
        denoise = "highpass=f=%d,arnndn=m=rnnoise" % hp_fc if have_arnndn() \
                  else "highpass=f=%d,afftdn=nf=-25,tn=1" % hp_fc
        tmpwav = os.path.join(indir, f"{base}_ceiling_clean_tmp.wav")
        m2 = np.max(np.abs(y_hp))+1e-12
        safe_write(tmpwav, 0.9*y_hp/m2, fs, 'PCM_24')
        subprocess.run(["ffmpeg","-y","-hide_banner","-nostats","-i",tmpwav,"-af",denoise,"-c:a","flac",tmp], check=False)
        try: os.remove(tmpwav)
        except: pass

    return {"ceiling_channels": len(sigs), "beam_rms": rms(y)}

def process_room_mics(x, fs, base, indir, cfg):
    chs = cfg.get("channels", [])
    labels = cfg.get("labels", [])
    if not chs or len(chs) != len(labels): return {"room_channels": 0}
    hp_fc = int(cfg.get("hp_cut_hz", 120))
    save_clean = bool(cfg.get("save_clean_copy", True))
    BHP, AHP = butter_hp(hp_fc, fs)
    count = 0
    for idx, lab in zip(chs, labels):
        if idx >= x.shape[1]: continue
        sig = x[:,idx].astype(np.float64)
        sig_hp = filt(BHP, AHP, sig)
        if save_clean:
            out = os.path.join(indir, f"{base}_room_{lab}_clean.wav")
            m = np.max(np.abs(sig_hp))+1e-12
            safe_write(out, 0.9*sig_hp/m, fs, 'PCM_24')
        count += 1
    return {"room_channels": count}

def process_ultra(x, fs, base, indir, cfg):
    chs = cfg.get("channels", [])
    labels = cfg.get("labels", [])
    if not chs or len(chs) != len(labels): return {"ultra_channels": 0, "ultra_events": 0}
    cb_lo, cb_hi = cfg.get("carrier_band_hz", [16000,22000])
    env_lp = int(cfg.get("env_lowpass_hz", 3000))
    save_env = bool(cfg.get("save_envelope", True))
    BB, AB = butter_bp(cb_lo, cb_hi, fs)
    BL, AL = butter_hp(30, fs)  # mild HP before env LP (avoid DC creep)
    total_events = 0
    for idx, lab in zip(chs, labels):
        if idx >= x.shape[1]: continue
        sig = x[:,idx].astype(np.float64)
        car = filt(BB, AB, sig)
        env = np.abs(hilbert(car))
        # light LP on envelope using ffmpeg for consistency
        tmpwav = os.path.join(indir, f"{base}_ultra_{lab}_env_tmp.wav")
        outwav = os.path.join(indir, f"{base}_ultra_{lab}_env.wav")
        m = np.max(np.abs(env))+1e-12
        safe_write(tmpwav, 0.9*env/m, fs, 'PCM_24')
        subprocess.run(["ffmpeg","-y","-hide_banner","-nostats","-i",tmpwav,
                        "-af", f"lowpass=f={env_lp}", "-c:a", "pcm_s24le", outwav], check=False)
        try: os.remove(tmpwav)
        except: pass

        # simple event count: envelope segments > 8 dB above median for ≥1.5 s
        e = filt(BL, AL, env)
        med = np.median(e)
        thr = med * (10**(8/20))
        above = (e > thr).astype(np.int32)
        # run length parsing (1.5 s)
        run = 0; events = 0
        for v in above:
            run = run+1 if v else 0
            if run >= int(1.5*fs):
                events += 1
                run = 0
        total_events += events
    return {"ultra_channels": len(chs), "ultra_events": total_events}

# --------- main -----------
if len(sys.argv) != 2:
    print("usage: process_hour_floor1.py /data/audio_gf/raw/<file>.flac")
    sys.exit(2)

infile = sys.argv[1]
base, indir = basepaths(infile)

x, fs = sf.read(infile, always_2d=True)
if fs != FS: raise SystemExit(f"Expected {FS} Hz, got {fs}")

# Run groups (quietly handles absent channels)
g_pz  = process_piezos(x, fs, base, indir, CFG.get("piezo_windows", {}))
g_ca  = process_ceiling_array(x, fs, base, indir, CFG.get("ceiling_array", {}))
g_rm  = process_room_mics(x, fs, base, indir, CFG.get("room_mics", {}))
g_ul  = process_ultra(x, fs, base, indir, CFG.get("ultra_heterodyne", {}))

# Metrics + index row (concise, no chatter)
os.makedirs(LOG_DIR, exist_ok=True)
metrics = {
  "input_file": os.path.basename(infile),
  "iso_start": iso_from_name(base),
  "fs": FS,
  **g_pz, **g_ca, **g_rm, **g_ul
}
with open(os.path.join(indir, f"{base}_floor1_metrics.json"), "w") as fh:
    json.dump(metrics, fh, indent=2)

hdr = ["input_file","iso_start","fs",
       "piezo_channels","piezo_events",
       "ceiling_channels","beam_rms",
       "room_channels",
       "ultra_channels","ultra_events"]
exists = os.path.exists(INDEX_CSV)
with open(INDEX_CSV, "a", newline="") as fh:
    w = csv.writer(fh)
    if not exists: w.writerow(hdr)
    w.writerow([
        metrics.get("input_file",""), metrics.get("iso_start",""), metrics.get("fs",0),
        metrics.get("piezo_channels",0), metrics.get("piezo_events",0),
        metrics.get("ceiling_channels",0), f"{metrics.get('beam_rms',0.0):.6f}",
        metrics.get("room_channels",0),
        metrics.get("ultra_channels",0), metrics.get("ultra_events",0)
    ])

