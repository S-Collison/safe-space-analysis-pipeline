import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch, get_window

def butter_bp(lo, hi, fs, order=4):
    from scipy.signal import butter
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='band')
    return b, a

def env_band(x, fs, lo, hi, smooth_s=0.2):
    b, a = butter_bp(lo, hi, fs)
    z = filtfilt(b, a, x)
    env = np.abs(hilbert(z))
    n = max(1, int(smooth_s*fs))
    if n > 1:
        from scipy.ndimage import uniform_filter1d
        env = uniform_filter1d(env, size=n)
    return env, z

def dbfs(x):
    return 20*np.log10(np.sqrt(np.mean(x*x) + 1e-18))

def spec_flatness(x, fs):
    nper = int(0.5*fs); win = get_window('hann', nper)
    f, pxx = welch(x, fs=fs, window=win, nperseg=nper, noverlap=nper//2)
    pxx += 1e-18
    return float(np.exp(np.mean(np.log(pxx))) / np.mean(pxx))

def goertzel_track(x, fs, f0, bin_width_hz=1.5):
    # Return magnitude (rms) around f0 using a small band via DFT bins
    n = int(round(fs / bin_width_hz))
    n = max(n, 1024)
    k = int(round(f0 * n / fs))
    w = 2*np.pi*k/n
    cw = np.cos(w); sw = np.sin(w)
    s_prev = s_prev2 = 0.0
    for xn in x[:n]:
        s = xn + 2*cw*s_prev - s_prev2
        s_prev2, s_prev = s_prev, s
    re = s_prev - s_prev2*cw
    im = s_prev2*sw
    mag = np.sqrt(re*re + im*im) / (n/2)
    return float(mag)

