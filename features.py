import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

#output params - we need to match these across the proj
FPS = 30
SR = 22050
HOP = SR // FPS
N_FFT = 2048
BANDS = {"low": (20, 250), "mid": (250, 4000), "high": (4000, SR / 2)}
BEATS_PER_BAR = 4


def normalise(x, pct=95):
    cap = np.percentile(x, pct) + 1e-9
    return np.clip(x / cap, 0, 1)


def extract(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    n_frames = int(np.ceil(len(y) / HOP))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))[:, :n_frames]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    feats = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        feats[name] = normalise(np.log1p(S[mask].mean(axis=0)))

    sub = np.log1p(S[(freqs >= 40) & (freqs < 120)].mean(axis=0))
    flux = np.maximum(0, np.diff(sub, prepend=sub[0]))
    flux = flux / (flux.max() + 1e-9)
    kick_frames = librosa.util.peak_pick(flux, pre_max=3, post_max=3, pre_avg=10,
                                         post_avg=10, delta=0.1, wait=8)
    kick = np.zeros(n_frames)
    kick[kick_frames[kick_frames < n_frames]] = 1

    chroma = librosa.feature.chroma_stft(S=S**2, sr=sr, hop_length=HOP)[:, :n_frames]

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    bar_starts = beats[::BEATS_PER_BAR]
    bar_bounds = np.append(bar_starts, n_frames)

    bar_of_frame = np.searchsorted(bar_starts, np.arange(n_frames), side="right") - 1

    bars = []
    for b in range(len(bar_starts)):
        s, e = bar_bounds[b], bar_bounds[b + 1]
        if e <= s:
            continue
        bars.append([b, s, e, s / FPS,
                     feats["low"][s:e].mean(), feats["mid"][s:e].mean(),
                     feats["high"][s:e].mean(), kick[s:e].sum(),
                     *chroma[:, s:e].mean(axis=1)])
    bars = np.array(bars)

    return feats, kick, chroma, bar_of_frame, bars, float(np.atleast_1d(tempo)[0]), n_frames


def save(feats, kick, bar_of_frame, bars, n_frames):
    t = np.arange(n_frames) / FPS
    np.savetxt("frames.csv",
               np.column_stack([np.arange(n_frames), t, feats["low"], feats["mid"],
                                feats["high"], kick, bar_of_frame]),
               delimiter=",", header="frame,time,low,mid,high,kick,bar",
               comments="", fmt=["%d", "%.4f", "%.4f", "%.4f", "%.4f", "%d", "%d"])
    chroma_cols = ",".join(f"c{i}" for i in range(12))
    np.savetxt("bars.csv", bars, delimiter=",",
               header=f"bar,start_frame,end_frame,time,low,mid,high,kicks,{chroma_cols}",
               comments="", fmt="%.4f")


def plot(feats, kick, chroma, bars, tempo, n_frames):
    t = np.arange(n_frames) / FPS
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for name in BANDS:
        ax[0].plot(t, feats[name], lw=0.5, label=name)
    ax[0].vlines(t[kick == 1], 0, 1, color="k", lw=0.3, alpha=0.3)
    ax[0].set_title(f"Per-frame features (tempo ≈ {tempo:.1f} BPM, {len(bars)} bars)")
    ax[0].legend(loc="upper right")
    ax[1].imshow(chroma, aspect="auto", origin="lower", extent=[0, t[-1], 0, 12])
    ax[1].set_title("Chroma (pitch classes)")
    ax[2].plot(bars[:, 3], bars[:, 4:7], marker=".")
    ax[2].set_title("Per-bar averages (low, mid, high) — the boredom model's input")
    ax[2].set_xlabel("time (s)")
    plt.tight_layout()
    plt.savefig("features.png", dpi=110)


if __name__ == "__main__":
    feats, kick, chroma, bar_of_frame, bars, tempo, n = extract(sys.argv[1])
    save(feats, kick, bar_of_frame, bars, n)
    plot(feats, kick, chroma, bars, tempo, n)
    print(f"{n} frames ({n / FPS:.1f} s), tempo ≈ {tempo:.1f} BPM, {len(bars)} bars")