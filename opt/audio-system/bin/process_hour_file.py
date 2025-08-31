#!/usr/bin/env python3
import sys, os, json, math, subprocess, csv, datetime
import numpy as np
import soundfile as sf
import numpy.linalg as LA
from scipy.signal import butter, lfilter, get_window, find_peaks, stft

CFG_PATH = "/opt/audio-system/config.json"

# ------------------------ load config ------------------------
if not os.path.exists(CFG_PATH):
    raise SystemExit(f"Missing {CFG_PATH}")
with open(CFG_PATH) as fh:
    CFG = json.load(fh)

FS      = int(CFG.get("fs", 48000))
VENTS   = list(CFG.get("vent_channels", [0,1]))
REF_CH  = CFG.get("ref_channel", None)
OPT_REF_FROM_VENT = CFG.get("optional_ref_from_vent", None)

MAX_TAU_S    = float(CFG.get("max_tau_ms", 1.2))/1000.0
SMOOTH       = float(CFG.get("delay_smooth", 0.90))
LMS_TAPS     = int(CFG.get("lms", {}).get("taps", 128))
LMS_MU       = float(CFG.get("lms", {}).get("mu", 8e-4))
COH_BAND     = tuple(CFG.get("gating", {}).get("coh_band_hz", [80,300]))
SPEECH_BAND  = tuple(CFG.get("gating", {}).get("speech_band_hz", [800,3500]))
COH_THRESH   = float(CFG.get("gating", {}).get("coh_thresh", 0.35))
REF_SPEECH_RATIO_MAX = float(CFG.get("gating", {}).get("ref_speech_ratio_max", 0.45))

GEOM = CFG.get("geometry", {})
GTYPE = GEOM.get("type", "linear")
C_SND = float(GEOM.get("speed_of_sound_mps", 343.0))
AXIS_DEG = float(GEOM.get("axis_degrees", 0.0))
SPC = float(GEOM.get("linear_spacing_m", 0.35))
MICS_XY = GEOM.get("mics_xy", None)

SCAN = CFG.get("scan", {})
AZ_DEG = list(SCAN.get("azimuths_deg", [-40,-20,0,20,40,110,150]))
SEL_METRIC = SCAN.get("select_metric", "speech_snr")
WRITE_ALL_BEAMS = bool(SCAN.get("write_all_beams", False))

# ------------------------ constants/filters -------------------
FRAME = 2048
HOP   = 1024

def butter_band(f1, f2, fs=FS, order=4):
    from scipy.signal import butter
    b,a = butter(order, [f1/(fs/2), f2/(fs/2)], btype='band')
    return b,a

def butter_high(f, fs=FS, order=4):
    from scipy.signal import butter
    b,a = butter(order, f/(fs/2), btype='high')
    return b,a

def filt(b,a,x): return lfilter(b,a,x)

b_hpf, a_hpf = butter_high(120, FS)
b_coh, a_coh = butter_band(*COH_BAND, fs=FS)
b_sp,  a_sp  = butter_band(*SPEECH_BAND, fs=FS)

def rms(x): return float(np.sqrt(np.mean(np.square(x)+1e-18)))

# ------------------------ geometry / delays -------------------
def deg2rad(d): return d*math.pi/180.0

def mic_xy_coords(n):
    if GTYPE == "explicit" and MICS_XY:
        assert len(MICS_XY) >= n
        return np.array(MICS_XY[:n], dtype=float)
    # linear along x-axis, may rotate by AXIS_DEG
    xs = np.arange(n)*SPC
    ys = np.zeros(n)
    pts = np.stack([xs, ys], axis=1)
    th = deg2rad(AXIS_DEG)
    R = np.array([[math.cos(th), -math.sin(th)],
                  [math.sin(th),  math.cos(th)]])
    return pts @ R.T

def steering_delays(pts_xy, az_deg_list):
    """Return dict: azimuth -> per-mic relative delays (s) w.r.t mic0."""
    delays = {}
    for az in az_deg_list:
        th = deg2rad(az)
        # unit look vector (cos,sin) in array plane
        u = np.array([math.cos(th), math.sin(th)])
        # projection along u gives extra path length for each mic
        proj = pts_xy @ u
        # convert to time; reference mic0 -> subtract proj[0]
        tau = (proj - proj[0]) / C_SND
        delays[az] = tau
    return delays

# ------------------------ beamforming -------------------------
def frac_delay_fft(x, delay_s, fs=FS):
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1/fs)
    X = np.fft.rfft(x)
    phase = np.exp(-1j*2*np.pi*freqs*delay_s)
    return np.fft.irfft(X * phase, n)

def beam_one_frame(segs, delays):
    # segs: list of per-mic frame-length arrays (windowed)
    aligned = []
    for s, d in zip(segs, delays):
        aligned.append(frac_delay_fft(s, d, FS))
    return np.mean(np.stack(aligned, axis=0), axis=0)

def speech_snr_metric(x_frame):
    # simple proxy: speech-band energy / low-band energy
    s = filt(b_sp, a_sp, x_frame)
    c = filt(b_coh, a_coh, x_frame)
    return (np.mean(s*s)+1e-12) / (np.mean(c*c)+1e-12)

# ------------------------ LMS cancel --------------------------
def lms_cancel(beam, ref, mu=LMS_MU, taps=LMS_TAPS):
    y = np.zeros_like(beam)
    w = np.zeros(taps)
    buf = np.zeros(taps)
    for n in range(len(beam)):
        buf[1:] = buf[:-1]
        buf[0]  = ref[n]
        v = np.dot(w, buf)
        e = beam[n] - v
        y[n] = e
        w += 2*mu*e*buf
    return y

def steering_vector(pts_xy, az_deg, freqs, c=C_SND):
    th = np.deg2rad(az_deg)
    u = np.array([np.cos(th), np.sin(th)])  # unit vector
    delays = (pts_xy @ u) / c               # per-mic delay vs origin
    # shape: (M mics, F freqs)
    return np.exp(-1j*2*np.pi*np.outer(delays, freqs))

def lcmv_weights(pts_xy, fs, n_fft, az_target, az_nulls, eps=1e-3):
    # Build weights W[f, m] for each frequency bin f and mic m
    freqs = np.fft.rfftfreq(n_fft, 1/fs)
    M = pts_xy.shape[0]
    W = np.zeros((len(freqs), M), dtype=np.complex128)
    for fi, f in enumerate(freqs):
        if f == 0:  # DC -> equal weights
            W[fi,:] = 1.0/M
            continue
        Sv_t = steering_vector(pts_xy, az_target, np.array([f]))[:,0]  # (M,)
        A = [Sv_t]
        b = [1.0]        # unity toward target
        for az in az_nulls:
            Sv_n = steering_vector(pts_xy, az, np.array([f]))[:,0]
            A.append(Sv_n)
            b.append(0.0) # null toward noise
        A = np.stack(A, axis=1)           # (M, K)
        R = np.eye(M) * eps               # loading; we don’t estimate noise cov here
        # LCMV closed-form: w = R^-1 A (A^H R^-1 A)^-1 g
        Rinv = LA.inv(R)
        temp = LA.inv(A.conj().T @ Rinv @ A)
        w = Rinv @ A @ (temp @ np.array(b))
        W[fi,:] = w
    return freqs, W


# ------------------------ main -------------------------------
if len(sys.argv) != 2:
    print("usage: process_hour_file.py /data/audio/raw/<file>.flac"); sys.exit(2)

infile = sys.argv[1]
base = os.path.splitext(os.path.basename(infile))[0]
indir = os.path.dirname(infile)

beam_out     = os.path.join(indir, base + "_beam.wav")
beam_cancel  = os.path.join(indir, base + "_beam_cancel.wav")
beam_clean   = os.path.join(indir, base + "_beam_clean.flac")
tones_csv    = os.path.join(indir, base + "_tones.csv")
metrics_json = os.path.join(indir, base + "_metrics.json")
index_csv    = "/data/audio/logs/hour_index.csv"

# load audio
x, fs = sf.read(infile, always_2d=True)
if fs != FS:
    raise SystemExit(f"Expected {FS} Hz, got {fs}")
NCH = x.shape[1]
for ch in VENTS:
    if ch >= NCH: raise SystemExit(f"vent channel {ch} not in file (has {NCH})")
if REF_CH is not None and REF_CH >= NCH:
    raise SystemExit(f"ref channel {REF_CH} not in file")

# Build LCMV weights once (fixed look + nulls)
M = len(vents)
pts = mic_xy_coords(M)
az_t = int(CFG.get("lcmv", {}).get("target_az_deg", 0))
az_nulls = list(CFG.get("lcmv", {}).get("null_az_deg", []))
n_fft = int(CFG.get("lcmv", {}).get("n_fft", 512))
eps = float(CFG.get("lcmv", {}).get("epsilon", 1e-3))

freqs, W = lcmv_weights(pts, FS, n_fft, az_t, az_nulls, eps)

# STFT beamforming
win = np.hanning(n_fft)
hop = n_fft // 2
def stft_sig(sig):
    frames = []
    for i in range(0, len(sig)-n_fft+1, hop):
        frames.append(np.fft.rfft(sig[i:i+n_fft]*win))
    return np.stack(frames, axis=0)  # (T, F)

X = [stft_sig(v) for v in vents]     # list of (T,F), mics
X = np.stack(X, axis=2)              # (T,F,M)
T, F, _ = X.shape
Y = np.zeros((T,F), dtype=np.complex128)
for fi in range(F):
    w = W[fi,:].reshape((M,1))       # (M,1)
    Y[:,fi] = (X[:,fi,:] @ w).ravel()

# iSTFT overlap-add
y_beam = np.zeros(T*hop + n_fft)
ola = np.zeros_like(y_beam)
for t in range(T):
    frame = np.fft.irfft(Y[t,:], n_fft)
    i = t*hop
    y_beam[i:i+n_fft] += frame*win
    ola[i:i+n_fft]    += win*win
ola[ola<1e-9] = 1.0
y_beam /= ola


# optional: write per-azimuth beams
beam_buffers = {az: np.zeros_like(vents[0]) for az in AZ_DEG} if WRITE_ALL_BEAMS else None
ola_all = np.zeros_like(vents[0]) if WRITE_ALL_BEAMS else None

for i in range(0, len(y_beam)-FRAME+1, HOP):
    segs = [v[i:i+FRAME].copy()*w for v in vents]
    best = None
    best_metric = -1e9
    beams = {}

    for az in AZ_DEG:
        dlys = delay_table[az]
        bf = beam_one_frame(segs, dlys)
        if SEL_METRIC == "energy":
            m = np.mean(bf*bf)
        else:
            m = speech_snr_metric(bf)
        beams[az] = bf
        if m > best_metric:
            best_metric = m
            best = az

    y_beam[i:i+FRAME] += beams[best]
    ola[i:i+FRAME]    += (w*w)

    if WRITE_ALL_BEAMS:
        for az, bf in beams.items():
            beam_buffers[az][i:i+FRAME] += bf
        ola_all[i:i+FRAME] += (w*w)

# overlap-add normalization
ola[ola<1e-9] = 1.0
y_beam /= ola

if WRITE_ALL_BEAMS:
    ola_all[ola_all<1e-9] = 1.0
    for az in AZ_DEG:
        beam_buffers[az] /= ola_all
        sf.write(os.path.join(indir, f"{base}_beam_az{int(az):+d}.wav"),
                 beam_buffers[az]/(np.max(np.abs(beam_buffers[az]))+1e-12)*0.9,
                 FS, subtype='PCM_24')

# high-pass for listening chain; raw beam stays preserved separately
y_hp = lfilter(b_hpf, a_hpf, y_beam)

# gated cancellation with optional ref (vent reused)
cancel_segments = []
if opt_ref is not None:
    blk = FS  # 1 s blocks
    y_c = np.zeros_like(y_hp)
    for start in range(0, len(y_hp), blk):
        sl = slice(start, min(start+blk, len(y_hp)))
        beam_seg = y_hp[sl]
        ref_seg  = opt_ref[sl]
        # band-limited corr in rumble band
        beam_c = lfilter(b_coh, a_coh, beam_seg)
        ref_c  = lfilter(b_coh, a_coh, ref_seg)
        coh = np.corrcoef(beam_c, ref_c)[0,1] if len(beam_c)>8 else 0.0
        if np.isnan(coh): coh = 0.0
        # speech energy ratio: if ref looks speechy, do NOT cancel
        def band_e(sig, b, a): 
            z = lfilter(b,a,sig); return float(np.mean(z*z + 1e-18))
        beam_sp = band_e(beam_seg, b_sp, a_sp)
        ref_sp  = band_e(ref_seg,  b_sp, a_sp)
        ratio = ref_sp / (beam_sp + 1e-12)

        do_cancel = (coh >= COH_THRESH) and (ratio <= REF_SPEECH_RATIO_MAX)
        if do_cancel:
            y_c[sl] = lms_cancel(beam_seg, ref_seg, mu=LMS_MU, taps=LMS_TAPS)
            cancel_segments.append((start/FS, sl.stop/FS))
        else:
            y_c[sl] = beam_seg
    y_cancel = y_c
else:
    y_cancel = y_hp

# write evidence-friendly derivatives
def norm(x):
    m = np.max(np.abs(x))+1e-12
    return 0.9*x/m

sf.write(beam_out,    norm(y_beam),   FS, subtype='PCM_24')
sf.write(beam_cancel, norm(y_cancel), FS, subtype='PCM_24')

# denoise listening copy (raw remains intact)
def have_arnndn():
    try:
        out = subprocess.run(["ffmpeg","-filters"], capture_output=True, text=True)
        return "arnndn" in out.stdout
    except:
        return False

denoise = "highpass=f=120,arnndn=m=rnnoise" if have_arnndn() else "highpass=f=120,afftdn=nf=-25,tn=1"
subprocess.run(["ffmpeg","-y","-hide_banner","-nostats","-i",beam_cancel,
                "-af",denoise,"-c:a","flac",beam_clean], check=False)

# tone logger 8–13 kHz on the *beam* (not the denoised copy)
f,t,Z = stft(y_beam, fs=FS, nperseg=2048, noverlap=1024, window='hann')
mag = np.abs(Z) + 1e-12
mask = (f>=8000) & (f<=13000)
band = mag[mask,:]
events = []
if band.size > 0:
    peaks = []
    for ti in range(band.shape[1]):
        spec = 20*np.log10(band[:,ti])
        baseline = np.median(spec)
        idx,_ = find_peaks(spec, height=baseline+10, distance=3)
        for k in idx:
            peaks.append((t[ti], float(f[mask][k]), float(spec[k]-baseline)))
    peaks.sort(key=lambda x: x[0])
    if peaks:
        t0, f0, _ = peaks[0]; t1 = t0
        for tt, ff, snr in peaks[1:]:
            if (tt - t1) <= 0.5 and abs(ff-f0) <= 150:
                t1 = tt; f0 = 0.7*f0 + 0.3*ff
            else:
                if (t1 - t0) >= 2.0:
                    events.append((t0, t1, f0))
                t0, f0, t1 = tt, ff, tt
        if (t1 - t0) >= 2.0:
            events.append((t0, t1, f0))

with open(tones_csv, "w") as fh:
    fh.write("start_s,end_s,freq_hz\n")
    for s,e,fq in events:
        fh.write(f"{s:.2f},{e:.2f},{fq:.1f}\n")

# metrics + CSV index
def iso_from_name(name):
    try:
        dt = datetime.datetime.strptime(name[:13], "%Y-%m-%d_%H")
        return dt.isoformat()
    except Exception:
        return ""

metrics = {
  "input_file": os.path.basename(infile),
  "iso_start": iso_from_name(base),
  "fs": FS,
  "vent_channels": VENTS,
  "ref_channel": REF_CH,
  "optional_ref_from_vent": OPT_REF_FROM_VENT,
  "azimuths_deg": AZ_DEG,
  "select_metric": SEL_METRIC,
  "beam_rms": rms(y_beam),
  "beam_cancel_rms": rms(y_cancel),
  "cancel_duty_pct": round(100.0*sum((e-s) for s,e in cancel_segments)/max(1e-9,len(y_beam)/FS),2) if cancel_segments else 0.0,
  "tones_count": len(events),
  "num_vent_mics": len(vents)
}
with open(metrics_json,"w") as fh:
    json.dump(metrics, fh, indent=2)

os.makedirs("/data/audio/logs", exist_ok=True)
index_csv = "/data/audio/logs/hour_index.csv"
hdr = ["input_file","iso_start","fs","vent_channels","ref_channel","optional_ref_from_vent",
       "azimuths_deg","select_metric","beam_rms","beam_cancel_rms","cancel_duty_pct","tones_count","num_vent_mics"]
exists = os.path.exists(index_csv)
with open(index_csv, "a", newline="") as fh:
    w = csv.writer(fh)
    if not exists:
        w.writerow(hdr)
    w.writerow([
        metrics["input_file"], metrics["iso_start"], metrics["fs"],
        ";".join(map(str,metrics["vent_channels"])),
        ("" if metrics["ref_channel"] is None else metrics["ref_channel"]),
        ("" if metrics["optional_ref_from_vent"] is None else metrics["optional_ref_from_vent"]),
        ";".join(map(str,metrics["azimuths_deg"])),
        metrics["select_metric"],
        f"{metrics['beam_rms']:.6f}",
        f"{metrics['beam_cancel_rms']:.6f}",
        f"{metrics['cancel_duty_pct']:.2f}",
        metrics["tones_count"],
        metrics["num_vent_mics"]
    ])

print("OK")

