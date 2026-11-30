"""Generate the static SVG diagrams in assets/ (pink/purple, same math as bode_app.py)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PINK, PURPLE, VIOLET, MAGENTA = "#EC4899", "#A855F7", "#7C3AED", "#BE185D"
plt.rcParams.update({"axes.facecolor": "#FDF4FF", "axes.edgecolor": VIOLET,
                     "axes.labelcolor": VIOLET, "xtick.color": "#6D28D9",
                     "ytick.color": "#6D28D9", "text.color": "#4A044E",
                     "axes.grid": True, "grid.color": "#E9D5FF"})

def bode(num, den, theta, w):
    s = 1j * w
    g = np.polyval(num, s) / np.polyval(den, s)
    return 20*np.log10(np.abs(g)), np.degrees(np.unwrap(np.angle(g))) - np.degrees(theta*w)

w = np.logspace(-2, 2, 800)
mag, ph = bode([3.0], [2.0, 1.0], 0.8, w)
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].axhspan(0, 60, color=PINK, alpha=0.10); ax[1].axhspan(-540, -180, color=MAGENTA, alpha=0.10)
ax[0].semilogx(w, mag, color=PINK, lw=2.5); ax[0].axhline(0, color=VIOLET, ls="--", lw=1.2)
ax[1].semilogx(w, ph, color=PURPLE, lw=2.5); ax[1].axhline(-180, color=MAGENTA, ls="--", lw=1.2)
ax[0].set_ylabel("Magnitude (dB)"); ax[1].set_ylabel("Phase (degrees, °)")
ax[1].set_xlabel("Frequency ω (rad/s)")
ax[0].set_title("Annotated example: G(s) = 3·e^(−0.8s) / (2s + 1)", color=VIOLET, weight="bold")
fig.tight_layout(); fig.savefig("assets/annotated_bode.svg"); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
for theta, c in [(0.0, "#F472B6"), (0.5, PINK), (1.5, PURPLE)]:
    m, p = bode([2.0], [3.0, 1.0], theta, w)
    ax[0].semilogx(w, m, color=c, lw=2.2, label=f"θ = {theta} s")
    ax[1].semilogx(w, p, color=c, lw=2.2, label=f"θ = {theta} s")
ax[0].axhline(0, color="grey", ls="--", lw=1); ax[1].axhline(-180, color="grey", ls="--", lw=1)
ax[0].set_ylabel("Magnitude (dB)"); ax[1].set_ylabel("Phase (degrees, °)")
ax[1].set_xlabel("Frequency ω (rad/s)")
ax[0].set_title("Effect of dead time θ: magnitude unchanged, phase lag grows", color=VIOLET, weight="bold")
ax[0].legend(); ax[1].legend(); fig.tight_layout()
fig.savefig("assets/dead_time_effect.svg"); plt.close(fig)
print("assets written")
