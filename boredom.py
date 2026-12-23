import numpy as np
import matplotlib.pyplot as plt

FPS = 30

# parameters to change
MEMORY_BARS = 16
W_ENERGY = 0.5
W_CHROMA = 0.5
NOISE_FLOOR = 0.3
DECAY = 0.07
START = 0.5



def load_bars(path="bars.csv"):
    bars = np.loadtxt(path, delimiter=",", skiprows=1)
    length = bars[:, 2] - bars[:, 1]
    ok = length < 1.5 * np.median(length)
    return bars[ok]


def novelty(bars):
    energy = bars[:, 4:8].copy()
    energy[:, 3] /= 4
    chroma = bars[:, 8:20]
    chroma = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)

    n = len(bars)
    nov_e, nov_c = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        past = slice(max(0, t - MEMORY_BARS), t)
        nov_e[t] = np.min(np.linalg.norm(energy[past] - energy[t], axis=1))
        nov_c[t] = np.min(1 - chroma[past] @ chroma[t])

    nov_e /= np.percentile(nov_e, 95) + 1e-9
    nov_c /= np.percentile(nov_c, 95) + 1e-9
    nov = W_ENERGY * nov_e + W_CHROMA * nov_c
    nov = np.maximum(0, nov - NOISE_FLOOR)
    return np.clip(nov, 0, 1.5), nov_e, nov_c


def engagement(nov):
    e = np.zeros(len(nov))
    level = START
    for t, x in enumerate(nov):
        level = level * (1 - DECAY) + GAIN * x * (1 - level)
        e[t] = np.clip(level, 0, 1)
    return e


def to_frames(bars, e_bar, n_frames):
    t_frames = np.arange(n_frames)
    return np.interp(t_frames, bars[:, 1], e_bar)


def plot(bars, nov_e, nov_c, e_bar, frames):
    t = bars[:, 3]
    fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    ax[0].plot(t, nov_e, label="energy novelty", lw=1)
    ax[0].plot(t, nov_c, label="chroma novelty", lw=1)
    ax[0].set_title(f"Novelty vs. the closest of the last {MEMORY_BARS} bars")
    ax[0].legend(loc="upper right")
    ax[1].plot(frames[:, 1], frames[:, 7], color="k")
    ax[1].fill_between(frames[:, 1], frames[:, 7], alpha=0.2, color="k")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Engagement (0 = bored, 1 = attentive)")
    ax[1].set_xlabel("time (s)")
    plt.tight_layout()
    plt.savefig("boredom.png", dpi=110)


if __name__ == "__main__":
    bars = load_bars("bars.csv")
    frames = np.loadtxt("frames.csv", delimiter=",", skiprows=1)
    nov, nov_e, nov_c = novelty(bars)
    e_bar = engagement(nov)
    e_frame = to_frames(bars, e_bar, len(frames))

    np.savetxt("engagement.csv", np.column_stack([frames[:, 0], frames[:, 1], e_frame]),
               delimiter=",", header="frame,time,engagement", comments="",
               fmt=["%d", "%.4f", "%.4f"])
    plot(bars, nov_e, nov_c, e_bar, np.column_stack([frames, e_frame]))
    print(f"{len(bars)} bars -> {len(frames)} frames, engagement range "
          f"{e_frame.min():.2f}-{e_frame.max():.2f}, mean {e_frame.mean():.2f}")