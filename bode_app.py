import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bode Plots & Stability Margins")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Pink & purple palette used everywhere in this site
    PINK = "#EC4899"
    LIGHT_PINK = "#F472B6"
    PURPLE = "#A855F7"
    VIOLET = "#7C3AED"
    LAVENDER = "#FAF5FF"
    MAGENTA = "#BE185D"
    SLATE = "#1E293B"
    EMERALD = "#10B981"
    CRIMSON = "#DC2626"
    AMBER = "#D97706"

    plt.rcParams.update(
        {
            "axes.facecolor": "#FDF4FF",
            "figure.facecolor": "white",
            "axes.edgecolor": VIOLET,
            "axes.labelcolor": VIOLET,
            "xtick.color": "#6D28D9",
            "ytick.color": "#6D28D9",
            "text.color": "#4A044E",
            "axes.grid": True,
            "grid.color": "#E9D5FF",
        }
    )
    return (
        AMBER,
        CRIMSON,
        EMERALD,
        LIGHT_PINK,
        MAGENTA,
        PINK,
        PURPLE,
        SLATE,
        VIOLET,
        mo,
        np,
        plt,
    )


@app.cell(hide_code=True)
def _(CRIMSON, EMERALD, MAGENTA, PINK, PURPLE, SLATE, VIOLET, np, plt):
    def bode_response(num, den, theta, w):
        """Evaluate G(jw) for G(s) = num(s)/den(s) * exp(-theta*s)."""
        s = 1j * w
        Gjw = np.polyval(num, s) / np.polyval(den, s)
        mag_db = 20 * np.log10(np.abs(Gjw))
        phase_deg = np.degrees(np.unwrap(np.angle(Gjw)))
        phase_deg = phase_deg - np.degrees(theta * w)  # dead time: phase only
        return Gjw, mag_db, phase_deg

    def find_crossing(w, y, target):
        """First frequency where y crosses target, log-interpolated."""
        x = np.log10(w)
        d = y - target
        for i in range(len(w) - 1):
            if d[i] == 0:
                return float(w[i]), float(y[i])
            if d[i] * d[i + 1] < 0:
                frac = d[i] / (d[i] - d[i + 1])
                xc = x[i] + frac * (x[i + 1] - x[i])
                return float(10**xc), float(target)
        return None, None

    def margins(w, mag_db, phase_deg):
        w_gc, _ = find_crossing(w, mag_db, 0.0)
        w_pc, _ = find_crossing(w, phase_deg, -180.0)
        gm_db = None
        pm_deg = None
        if w_pc is not None:
            mag_at_pc = float(np.interp(np.log10(w_pc), np.log10(w), mag_db))
            gm_db = -mag_at_pc
        if w_gc is not None:
            ph_at_gc = float(np.interp(np.log10(w_gc), np.log10(w), phase_deg))
            pm_deg = 180.0 + ph_at_gc
        return w_gc, w_pc, gm_db, pm_deg

    def make_bode_fig(w, mag_db, phase_deg, w_gc, w_pc, title, asym_mag=None, break_freqs=None):
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        axm, axp = axes
        # Danger-zone shading in crimson: magnitude above 0 dB, phase below -180 deg
        axm.axhspan(0, max(60, mag_db.max() + 10), color=CRIMSON, alpha=0.08)
        axp.axhspan(-540, -180, color=CRIMSON, alpha=0.08)
        axm.semilogx(w, mag_db, color=PINK, lw=2.5, label="Magnitude")
        # Reference thresholds in dark slate so they never collide with the response curves
        axm.axhline(0, color=SLATE, lw=1.4, ls="--")
        axp.semilogx(w, phase_deg, color=PURPLE, lw=2.5, label="Phase")
        axp.axhline(-180, color=SLATE, lw=1.4, ls="--")
        if asym_mag is not None:
            axm.semilogx(w, asym_mag, color=SLATE, lw=1.6, ls=":", label="Straight-line asymptote")
        if break_freqs:
            for _bf in break_freqs:
                if 0.01 <= _bf <= 100:
                    axm.axvline(_bf, color=SLATE, lw=1.0, ls=":", alpha=0.6)
                    axp.axvline(_bf, color=SLATE, lw=1.0, ls=":", alpha=0.6)
                    axm.annotate(f"break {_bf:.2g} rad/s", (_bf, mag_db.min()), rotation=90, fontsize=7, color=SLATE)
        if w_gc is not None:
            axm.plot(w_gc, 0, "o", color=VIOLET, ms=9)
            axm.annotate(
                "gain crossover\n$\\omega_{gc}$",
                (w_gc, 0),
                textcoords="offset points",
                xytext=(8, 10),
                color=VIOLET,
                fontsize=9,
            )
            axp.plot(w_gc, float(np.interp(np.log10(w_gc), np.log10(w), phase_deg)), "o", color=VIOLET, ms=9)
        if w_pc is not None:
            axp.plot(w_pc, -180, "o", color=MAGENTA, ms=9)
            axp.annotate(
                "phase crossover\n$\\omega_{pc}$",
                (w_pc, -180),
                textcoords="offset points",
                xytext=(8, -28),
                color=MAGENTA,
                fontsize=9,
            )
            axm.plot(w_pc, float(np.interp(np.log10(w_pc), np.log10(w), mag_db)), "o", color=MAGENTA, ms=9)
        # Explicit GM / PM vertical brackets: emerald when positive, crimson when not
        if w_pc is not None:
            _mag_pc = float(np.interp(np.log10(w_pc), np.log10(w), mag_db))
            _gm = -_mag_pc
            _c = EMERALD if _gm > 0 else CRIMSON
            axm.vlines(w_pc, _mag_pc, 0, color=_c, lw=3)
            axm.annotate(f"GM = {_gm:+.1f} dB", (w_pc, _mag_pc / 2), textcoords="offset points", xytext=(8, 0), color=_c, fontsize=10, weight="bold")
        if w_gc is not None:
            _ph_gc = float(np.interp(np.log10(w_gc), np.log10(w), phase_deg))
            _pm = 180.0 + _ph_gc
            _c2 = EMERALD if _pm > 0 else CRIMSON
            axp.vlines(w_gc, -180, _ph_gc, color=_c2, lw=3)
            axp.annotate(f"PM = {_pm:+.0f}°", (w_gc, (-180 + _ph_gc) / 2), textcoords="offset points", xytext=(8, 0), color=_c2, fontsize=10, weight="bold")
        axm.set_ylabel("Magnitude (dB)")
        axp.set_ylabel("Phase (degrees, °)")
        axp.set_xlabel("Frequency ω (rad/s)")
        axm.set_title(title, color=VIOLET, fontsize=12, weight="bold")
        axm.legend(loc="best")
        axp.legend(loc="best")
        fig.tight_layout()
        return fig

    def closed_loop_tf(num, den, theta):
        """Closed-loop T(s) = G_OL/(1+G_OL), dead time via first-order Pade."""
        n = np.array(num, dtype=float)
        d = np.array(den, dtype=float)
        if theta > 0:
            n = np.convolve(n, [-theta / 2.0, 1.0])
            d = np.convolve(d, [theta / 2.0, 1.0])
        if len(n) < len(d):
            n = np.concatenate([np.zeros(len(d) - len(n)), n])
        d_cl = d + n
        return n, d_cl

    def step_response(num, den, t_end=60.0, dt=0.05):
        """Unit step response of a proper transfer function via state-space RK4."""
        den_n = np.array(den, dtype=float) / den[0]
        num_n = np.array(num, dtype=float) / den[0]
        if len(num_n) < len(den_n):
            num_n = np.concatenate([np.zeros(len(den_n) - len(num_n)), num_n])
        order = len(den_n) - 1
        if order == 0:
            t = np.arange(0, t_end, dt)
            return t, np.full_like(t, num_n[0] / den_n[0])
        direct = num_n[0]
        rem = num_n - direct * den_n
        a = den_n[1:]
        b = rem[1:]
        A = np.zeros((order, order))
        A[0, :] = -a
        A[1:, :-1] = np.eye(order - 1)
        B = np.zeros(order); B[0] = 1.0
        steps = int(t_end / dt)
        x = np.zeros(order)
        t = np.zeros(steps); y = np.zeros(steps)
        for i in range(steps):
            t[i] = i * dt
            y[i] = float(b @ x) + direct
            def f(xx):
                return A @ xx + B
            k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if np.max(np.abs(x)) > 1e6:
                y[i + 1:] = y[i]
                break
        return t, y

    return bode_response, closed_loop_tf, find_crossing, make_bode_fig, margins, step_response


@app.cell(hide_code=True)
def _(mo):
    preset = mo.ui.dropdown(
        options=[
            "First-Order",
            "First-Order + Dead Time (FOPDT)",
            "Second-Order",
            "Integrating",
            "Lead-Lag",
            "CSTR Temperature Control (First-Order + Dead Time)",
            "Gravity-Drained Surge Tank (Integrating)",
            "Heat Exchanger + Valve Dynamics (Second-Order + Dead Time)",
            "Custom transfer function",
        ],
        value="First-Order + Dead Time (FOPDT)",
        label="Process model Gp(s) — the margins are for the open loop, Kc × Gp(s)",
    )
    kc_slider = mo.ui.slider(0.1, 10.0, step=0.1, value=1.0, label="Controller gain Kc (–) — open-loop gain multiplier")
    asym_toggle = mo.ui.checkbox(value=False, label="Show straight-line asymptotes and break frequencies")
    k_slider = mo.ui.slider(0.1, 10.0, step=0.1, value=2.0, label="Gain K (–)")
    tau_slider = mo.ui.slider(0.5, 10.0, step=0.1, value=3.0, label="Time constant τ (s)")
    tau2_slider = mo.ui.slider(0.5, 10.0, step=0.1, value=1.0, label="Second time constant / lead τ₂ (s)")
    theta_slider = mo.ui.slider(0.0, 5.0, step=0.1, value=1.0, label="Dead time θ (s)")
    zeta_slider = mo.ui.slider(0.1, 2.0, step=0.05, value=0.4, label="Damping ratio ζ (–)")
    num_text = mo.ui.text(value="2", label="Custom numerator coefficients (comma-separated, highest power first)")
    den_text = mo.ui.text(value="3, 1", label="Custom denominator coefficients (comma-separated, highest power first)")

    q1 = mo.ui.radio(
        options={
            "60 degrees": "60 degrees",
            "120 degrees": "120 degrees",
            "-60 degrees": "-60 degrees",
            "0 degrees": "0 degrees",
        },
        label="Question 1. At the gain crossover frequency the phase is minus 120 degrees. What is the phase margin?",
    )
    q2 = mo.ui.radio(
        options={
            "Phase margin increases": "pm_up",
            "Phase margin decreases": "pm_down",
            "Magnitude decreases, and the phase is unchanged": "mag_down",
            "Nothing changes": "nothing",
        },
        label="Question 2. You increase the dead time in a first-order plus dead time process. What happens?",
    )
    q3 = mo.ui.radio(
        options={
            "How much the gain can increase, in decibels, before the loop goes unstable, measured at the phase crossover frequency": "gm_def",
            "How much extra phase lag, in degrees, the loop can tolerate before it goes unstable, measured at the gain crossover frequency": "pm_def",
            "The steady-state gain of the process": "k_def",
            "The frequency where the magnitude is 0 decibels": "tau_def",
        },
        label="Question 3. What is the gain margin?",
    )
    q4 = mo.ui.radio(
        options={
            "Stable — both margins are positive": "stable",
            "Unstable — a loop is only stable when both of its margins are negative": "unstable",
            "Marginally stable — positive margins mean the loop sits exactly on the edge of instability": "marginal",
            "Impossible to say — gain margin and phase margin say nothing about stability": "unknown",
        },
        label="Question 4. A loop has a gain margin of 8 decibels and a phase margin of 45 degrees. How would you describe it?",
    )
    return (
        asym_toggle,
        den_text,
        k_slider,
        kc_slider,
        num_text,
        preset,
        q1,
        q2,
        q3,
        q4,
        tau2_slider,
        tau_slider,
        theta_slider,
        zeta_slider,
    )


@app.cell(hide_code=True)
def _(
    asym_toggle,
    bode_response,
    den_text,
    k_slider,
    kc_slider,
    margins,
    np,
    num_text,
    preset,
    tau2_slider,
    tau_slider,
    theta_slider,
    zeta_slider,
):
    K = k_slider.value
    Kc = kc_slider.value
    tau = tau_slider.value
    tau2 = tau2_slider.value
    theta_val = theta_slider.value
    zeta = zeta_slider.value
    parse_error = ""
    if preset.value == "First-Order":
        num, den, th = [K], [tau, 1.0], 0.0
        tf_latex = "G(s) = K / (τs + 1)"
    elif preset.value == "First-Order + Dead Time (FOPDT)":
        num, den, th = [K], [tau, 1.0], theta_val
        tf_latex = "G(s) = K·e^(−θs) / (τs + 1)"
    elif preset.value == "Second-Order":
        num, den, th = [K], [tau * tau, 2 * zeta * tau, 1.0], theta_val
        tf_latex = "G(s) = K / (τ²s² + 2ζτs + 1)"
    elif preset.value == "Integrating":
        num, den, th = [K], [tau, 0.0], theta_val
        tf_latex = "G(s) = K·e^(−θs) / (τs)"
    elif preset.value == "CSTR Temperature Control (First-Order + Dead Time)":
        num, den, th = [K], [tau, 1.0], theta_val
        tf_latex = "Gp(s) = K·e^(−θs) / (τs + 1) — reactor temperature loop"
    elif preset.value == "Gravity-Drained Surge Tank (Integrating)":
        num, den, th = [K], [tau, 0.0], theta_val
        tf_latex = "Gp(s) = K·e^(−θs) / (τs) — tank level, integrating"
    elif preset.value == "Heat Exchanger + Valve Dynamics (Second-Order + Dead Time)":
        num, den, th = [K], [tau * tau, 2 * zeta * tau, 1.0], theta_val
        tf_latex = "Gp(s) = K·e^(−θs) / (τ²s² + 2ζτs + 1) — exchanger + valve"
    elif preset.value == "Lead-Lag":
        num, den, th = [K * tau2, K], [tau, 1.0], theta_val
        tf_latex = "G(s) = K (τ₂s + 1) / (τs + 1)"
    else:
        th = theta_val
        tf_latex = "Custom G(s) = num(s) / den(s) · e^(−θs)"
        try:
            num = [float(x) for x in num_text.value.split(",") if x.strip() != ""]
            den = [float(x) for x in den_text.value.split(",") if x.strip() != ""]
            if not num or not den or den[0] == 0:
                raise ValueError("bad coefficients")
        except Exception:
            num, den = [1.0], [1.0, 1.0]
            parse_error = "⚠️ Could not parse those coefficients — showing 1/(s+1) instead. Use comma-separated numbers, e.g. numerator `2`, denominator `3, 1`."

    num = [Kc * _c for _c in num]  # open loop: G_OL(s) = Kc * Gp(s)
    w = np.logspace(-2, 2, 800)
    _Gjw, mag_db, phase_deg = bode_response(num, den, th, w)
    w_gc, w_pc, gm_db, pm_deg = margins(w, mag_db, phase_deg)

    if gm_db is None and pm_deg is None:
        verdict = "No crossover found in 0.01–100 rad/s — margins are effectively infinite for this range."
        verdict_colour = "#059669"
    elif (gm_db is None or gm_db > 0) and (pm_deg is None or pm_deg > 0):
        if (pm_deg is not None and pm_deg < 30) or (gm_db is not None and gm_db < 6):
            verdict = "Stable, but with small margins — expect oscillatory, fragile behaviour. Rules of thumb: PM ≥ 30–45° and GM ≥ 6 dB."
            verdict_colour = "#D97706"
        else:
            verdict = "Stable with healthy margins — the closed loop should be well damped and robust."
            verdict_colour = "#059669"
    else:
        verdict = "Unstable (or on the edge): a negative gain or phase margin means the closed loop will not settle."
        verdict_colour = "#DC2626"

    if gm_db is not None and w_pc is not None:
        ku_controller = Kc * 10 ** (gm_db / 20.0)
        pu = 2 * 3.141592653589793 / w_pc
        zn_kc = 0.6 * ku_controller
        zn_ti = 0.5 * pu
        zn_td = 0.125 * pu
        tl_kc = ku_controller / 2.2
        tl_ti = 2.2 * pu
        tl_td = pu / 6.3
        tuning_md = (
            f"| Ultimate controller gain | Ku | {ku_controller:.2f} (–) |\n"
            f"| Ultimate period | Pu | {pu:.2f} s |\n\n"
            f"**Tuning from Ku and Pu:** Ziegler–Nichols PID — controller gain {zn_kc:.2f}, "
            f"integral time {zn_ti:.2f} s, derivative time {zn_td:.2f} s. "
            f"Tyreus–Luyben (more conservative) — controller gain {tl_kc:.2f}, "
            f"integral time {tl_ti:.2f} s, derivative time {tl_td:.2f} s."
        )
    else:
        tuning_md = "Ultimate gain and period: — (no phase crossover in range, so no Ziegler–Nichols / Tyreus–Luyben settings)"

    if asym_toggle.value:
        _zeros = np.roots(num) if len(num) > 1 else np.array([])
        _poles = np.roots(den) if len(den) > 1 else np.array([])
        _nz0 = int(np.sum(np.abs(_zeros) < 1e-9))
        _np0 = int(np.sum(np.abs(_poles) < 1e-9))
        _num_r = num
        for _ in range(_nz0):
            _num_r = _num_r[:-1]
        _den_r = den
        for _ in range(_np0):
            _den_r = _den_r[:-1]
        _C = (_num_r[-1] if len(_num_r) else 1.0) / (_den_r[-1] if len(_den_r) else 1.0)
        asym_mag = 20 * np.log10(abs(_C)) + (_nz0 - _np0) * 20 * np.log10(w)
        _breaks = []
        for _z in _zeros:
            if abs(_z) > 1e-9:
                asym_mag = asym_mag + 20 * np.maximum(0, np.log10(w / abs(_z)))
                _breaks.append(float(abs(_z)))
        for _pole in _poles:
            if abs(_pole) > 1e-9:
                asym_mag = asym_mag - 20 * np.maximum(0, np.log10(w / abs(_pole)))
                _breaks.append(float(abs(_pole)))
        break_freqs = sorted(set(round(_b, 6) for _b in _breaks))
    else:
        asym_mag = None
        break_freqs = None

    def fmt(val, unit):
        return "— (no crossover)" if val is None else f"{val:.2f} {unit}"

    metrics_md = (
        "## 📊 Live stability margins\n\n"
        "| Quantity | Symbol | Value |\n"
        "|---|---|---|\n"
        f"| Gain crossover frequency | ω_gc | {fmt(w_gc, 'rad/s')} |\n"
        f"| Phase crossover frequency | ω_pc | {fmt(w_pc, 'rad/s')} |\n"
        f"| Gain margin | GM | {fmt(gm_db, 'dB')} |\n"
        f"| Phase margin | PM | {fmt(pm_deg, '°')} |\n"
        f"{tuning_md.splitlines()[0] if gm_db is not None and w_pc is not None else '| Ultimate controller gain | Ku | — |'}\n"
        f"{tuning_md.splitlines()[1] if gm_db is not None and w_pc is not None else '| Ultimate period | Pu | — |'}\n\n"
        f"**Open loop:** G_OL(s) = Kc × Gp(s), with {tf_latex} &nbsp;•&nbsp; process gain K = {K} (–), controller gain Kc = {Kc} (–), τ = {tau} s, θ = {th} s, ζ = {zeta} (–)\n\n"
        f"{tuning_md.split(chr(10) + chr(10), 1)[1] if chr(10) + chr(10) in tuning_md else tuning_md}\n\n"
        f"<span style='color:{verdict_colour}'><strong>Verdict: {verdict}</strong></span>\n\n"
        f"{parse_error}"
    )
    return asym_mag, break_freqs, den, mag_db, metrics_md, num, phase_deg, th, w, w_gc, w_pc


@app.cell(hide_code=True)
def _(bode_response, make_bode_fig, margins, np):
    # Static, annotated teaching diagram (does not change with the sliders)
    _w = np.logspace(-2, 2, 800)
    _, _mag, _ph = bode_response([3.0], [2.0, 1.0], 0.8, _w)
    _wgc, _wpc, _gm, _pm = margins(_w, _mag, _ph)
    static_fig = make_bode_fig(
        _w,
        _mag,
        _ph,
        _wgc,
        _wpc,
        "Annotated example: G(s) = 3·e^(−0.8s) / (2s + 1)  —  GM ≈ "
        + (f"{_gm:.1f} dB, PM ≈ {_pm:.0f}°" if _gm is not None and _pm is not None else "see text"),
    )
    return (static_fig,)


@app.cell(hide_code=True)
def _(LIGHT_PINK, PINK, PURPLE, bode_response, np, plt):
    _w2 = np.logspace(-2, 1.5, 600)
    fig_dt, _axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for _theta, _colour in [(0.0, LIGHT_PINK), (0.5, PINK), (1.5, PURPLE)]:
        _, _m, _p = bode_response([2.0], [3.0, 1.0], _theta, _w2)
        _axes[0].semilogx(_w2, _m, color=_colour, lw=2.2, label=f"θ = {_theta} s")
        _axes[1].semilogx(_w2, _p, color=_colour, lw=2.2, label=f"θ = {_theta} s")
    _axes[0].axhline(0, color="grey", lw=1, ls="--")
    _axes[1].axhline(-180, color="grey", lw=1, ls="--")
    _axes[0].set_ylabel("Magnitude (dB)")
    _axes[1].set_ylabel("Phase (degrees, °)")
    _axes[1].set_xlabel("Frequency ω (rad/s)")
    _axes[0].set_title(
        "Effect of dead time θ: magnitude is unchanged, phase lag grows",
        color="#7C3AED",
        weight="bold",
    )
    _axes[0].legend()
    _axes[1].legend()
    fig_dt.tight_layout()
    return (fig_dt,)


@app.cell(hide_code=True)
def _(asym_mag, break_freqs, mag_db, make_bode_fig, phase_deg, preset, w, w_gc, w_pc):
    live_fig = make_bode_fig(
        w,
        mag_db,
        phase_deg,
        w_gc,
        w_pc,
        f"Open-loop Bode plot — G_OL(s) = Kc × Gp(s) — {preset.value}",
        asym_mag=asym_mag,
        break_freqs=break_freqs,
    )
    return (live_fig,)


@app.cell(hide_code=True)
def _(PURPLE, SLATE, closed_loop_tf, den, np, num, plt, step_response, th):
    _cl_num, _cl_den = closed_loop_tf(num, den, th)
    _t, _y = step_response(_cl_num, _cl_den, t_end=60.0, dt=0.05)
    step_fig, _ax = plt.subplots(figsize=(9, 3.6))
    _ax.plot(_t, np.clip(_y, -5, 10), color=PURPLE, lw=2.5, label="Process variable (closed loop)")
    _ax.axhline(1.0, color=SLATE, lw=1.4, ls="--", label="Setpoint (unit step)")
    _ax.axhline(0.0, color=SLATE, lw=0.8)
    _ax.set_xlabel("Time (s)")
    _ax.set_ylabel("Process variable (–)")
    _ax.set_title(
        "Closed-loop setpoint step response: T(s) = G_OL(s) / (1 + G_OL(s)) — dead time via first-order Padé approximation",
        color="#7C3AED",
        weight="bold",
        fontsize=10,
    )
    _ax.legend(loc="best")
    step_fig.tight_layout()
    return (step_fig,)


@app.cell(hide_code=True)
def _(q1, q2, q3, q4):
    _answers = {"q1": "60 degrees", "q2": "pm_down", "q3": "gm_def", "q4": "stable"}
    _given = {"q1": q1.value, "q2": q2.value, "q3": q3.value, "q4": q4.value}
    _correct_why = {
        "q1": "Phase margin = 180 degrees + the phase at the gain crossover frequency = 180 degrees + (minus 120 degrees) = **60 degrees**.",
        "q2": "Dead time adds phase lag and changes magnitude **not at all**, so the phase margin falls.",
        "q3": "The gain margin is read at the phase crossover frequency: how much gain, in decibels, can be added before instability.",
        "q4": "A gain margin of 8 decibels and a phase margin of 45 degrees are both positive and meet the usual rules of thumb — **stable and reasonably robust**.",
    }
    _wrong_why = {
        ("q1", "120 degrees"): "120 degrees is the size of the phase lag itself; the margin is what is left before the phase reaches minus 180 degrees.",
        ("q1", "-60 degrees"): "The sign flips if you subtract instead of adding — the formula is 180 degrees plus the phase.",
        ("q1", "0 degrees"): "Zero degrees of margin would mean the phase is already at minus 180 degrees at the gain crossover frequency.",
        ("q2", "pm_up"): "More dead time means more phase lag at every frequency, and extra lag can only shrink the phase margin.",
        ("q2", "mag_down"): "Dead time does not change magnitude at all — it is a pure time shift, so it only appears in the phase.",
        ("q2", "nothing"): "Dead time changes the phase plot, so the margins change even though the magnitude plot stays exactly where it was.",
        ("q3", "pm_def"): "That describes the phase margin — extra phase lag tolerated, measured at the gain crossover frequency.",
        ("q3", "k_def"): "The steady-state gain is just the process gain; the gain margin is about how much gain can be added before instability.",
        ("q3", "tau_def"): "That describes the gain crossover frequency, which is a frequency, not a margin.",
        ("q4", "unstable"): "Negative margins would mean instability — here both margins are positive.",
        ("q4", "marginal"): "Marginal stability means a margin of exactly zero; positive margins mean the loop is genuinely stable.",
        ("q4", "unknown"): "The margins are exactly the tool for judging this — and both of them are positive here.",
    }
    _score = sum(1 for _k in _answers if _given[_k] == _answers[_k])
    _done = sum(1 for _v in _given.values() if _v is not None)
    if _done == 0:
        quiz_feedback = "Answer the questions above — your score and explanations will appear here as you go."
    else:
        _lines = [f"**Score so far: {_score} / {_done} answered** ({_score} / 4 total)", ""]
        for _qid, _qlabel in [("q1", "Question 1"), ("q2", "Question 2"), ("q3", "Question 3"), ("q4", "Question 4")]:
            _g = _given[_qid]
            if _g is None:
                continue
            if _g == _answers[_qid]:
                _lines.append(f"- {_qlabel}: Correct — {_correct_why[_qid]}")
            else:
                _lines.append(f"- {_qlabel}: Not quite — {_wrong_why.get((_qid, _g), 'That answer is not right.')} The correct answer: {_correct_why[_qid]}")
        quiz_feedback = "\n".join(_lines)
    return (quiz_feedback,)


@app.cell(hide_code=True)
def _(
    asym_toggle,
    den_text,
    fig_dt,
    k_slider,
    kc_slider,
    live_fig,
    metrics_md,
    mo,
    num_text,
    preset,
    q1,
    q2,
    q3,
    q4,
    quiz_feedback,
    static_fig,
    step_fig,
    tau2_slider,
    tau_slider,
    theta_slider,
    zeta_slider,
):
    intro = mo.md(
        r"""
        <div style="background:linear-gradient(90deg,#EC4899,#A855F7);padding:26px 28px;border-radius:14px;color:white">
        <h1 style="color:white;margin:0;font-size:2.6em;font-weight:900;line-height:1.15">Bode Plots, Gain Margin &amp; Phase Margin</h1>
        <p style="color:white;margin:8px 0 0 0;font-size:1.25em">Process Dynamics &amp; Control — frequency response, made interactive</p>
        </div>

        # What is a Bode plot?

        A **Bode plot** shows how a process responds to a sinusoidal input at every
        frequency $\omega$ (rad/s). It is the frequency response of the transfer
        function $G(s)$, evaluated on the imaginary axis, $s = j\omega$:

        $$G(j\omega) = |G(j\omega)| \; e^{\,j \angle G(j\omega)}$$

        It has **two graphs, sharing a logarithmic frequency axis**:

        - **Magnitude plot** — $20\log_{10}|G(j\omega)|$ in **decibels (dB)** vs. $\omega$ (rad/s).
          It tells you how much the process amplifies (positive dB) or attenuates (negative dB) at each frequency.
        - **Phase plot** — $\angle G(j\omega)$ in **degrees (°)** vs. $\omega$ (rad/s).
          It tells you how much the output lags the input. Lags grow with time constants and dead time.

        ## Physical intuition: a sine wave into a tank

        Imagine forcing a sinusoidal wiggle onto the inlet flow of a heated tank or
        reactor — flow up, down, up, down, at frequency $\omega$ (rad/s). The outlet
        temperature (or tank level) also wiggles at that same frequency, but two things
        change, and they are the whole content of a Bode plot:

        - **Amplitude ratio (magnitude):** how much the output wave shrinks or grows
          compared with the input wave — plotted in decibels (dB).
        - **Phase shift:** how far the output wave lags behind the input wave —
          plotted in degrees (°). Big vessels, slow valves and dead time all add lag.

        Sweep the wiggle from very slow to very fast and record those two numbers at
        every frequency: that *is* the frequency response.

        ## Open loop vs. closed loop — read this before the margins

        The stability margins on this page apply to the **open-loop** transfer
        function, the product of everything around the loop:

        $$G_{OL}(s) = G_c(s)\,G_v(s)\,G_p(s)\,G_m(s)$$

        (controller × valve × process × measurement). The explorer below models the
        process $G_p(s)$ and folds the rest of the loop into a single controller gain
        $K_c$, so the plotted curve is $G_{OL}(s) = K_c \times G_p(s)$. That is why
        raising $K_c$ lifts the magnitude plot straight up — by $20\log_{10}K_c$ dB —
        while the phase plot does not move at all, and why both margins shrink until
        the loop goes unstable. The margins are *not* a property of the process alone.

        ## Why process engineers care

        Put a controller around the process and the loop can go unstable if, at some
        frequency, the signal comes back **in phase** ($\angle = -180°$) with
        **gain $\geq 1$ (0 dB)**. Bode plots let you see how close you are to that
        edge — that distance is exactly what the stability margins measure.

        ## The four numbers that matter

        | Quantity | Symbol | Definition |
        |---|---|---|
        | Gain crossover frequency | $\omega_{gc}$ | Frequency where magnitude $= 0$ dB |
        | Phase crossover frequency | $\omega_{pc}$ | Frequency where phase $= -180°$ |
        | Gain margin | $GM$ | $GM = -\lvert G(j\omega_{pc})\rvert_{dB}$ — gain you can add before instability |
        | Phase margin | $PM$ | $PM = 180° + \angle G(j\omega_{gc})$ — extra phase lag you can tolerate |

        **Rules of thumb for a good loop:** $PM \approx 30°\text{–}45°$ or more, and $GM \geq 6$ dB.
        Negative margins mean the closed loop is unstable. The pink shading on the
        plots below marks the danger zones: magnitude above 0 dB, and phase below $-180°$.

        ## Reading the shape

        - A first-order lag $K/(\tau s+1)$ is flat at $20\log_{10}K$ dB, then rolls off at
          **−20 dB/decade** past the corner frequency $\omega = 1/\tau$ rad/s; its phase goes $0° \to -90°$.
        - Each extra pole adds another −20 dB/decade and another $-90°$ of lag.
        - **Dead time** $e^{-\theta s}$ changes *phase only*: $\angle$ drops by $\theta\omega$ (converted to degrees), magnitude is untouched — see the second diagram below.
        - **Increasing $K$** lifts the whole magnitude plot up (phase unchanged), shrinking both margins.
        """
    )

    code_text = '''
        import numpy as np

        def bode_response(num, den, theta, w):
            s = 1j * w                                   # s = jw
            Gjw = np.polyval(num, s) / np.polyval(den, s)
            mag_db = 20 * np.log10(np.abs(Gjw))          # magnitude in dB
            phase_deg = np.degrees(np.unwrap(np.angle(Gjw)))
            phase_deg = phase_deg - np.degrees(theta * w)  # dead time
            return Gjw, mag_db, phase_deg

        def find_crossing(w, y, target):
            # first crossing of y = target, interpolated on a log-frequency axis
            ...

        def margins(w, mag_db, phase_deg):
            w_gc, _ = find_crossing(w, mag_db, 0.0)       # magnitude = 0 dB
            w_pc, _ = find_crossing(w, phase_deg, -180.0) # phase = -180 deg
            gm_db = -mag_at(w_pc)                         # GM in dB
            pm_deg = 180.0 + phase_at(w_gc)               # PM in degrees
            return w_gc, w_pc, gm_db, pm_deg
        '''

    scipy_text = '''
        # The same calculations with standard libraries (for lab reports)

        import numpy as np
        from scipy import signal
        import control as ct   # python-control: pip install control

        # FOPDT open loop: G_OL(s) = Kc * K * exp(-theta*s) / (tau*s + 1)
        Kc, K, tau, theta = 1.0, 2.0, 3.0, 1.0
        sys = signal.TransferFunction([Kc * K], [tau, 1.0])
        w = np.logspace(-2, 2, 800)
        w, mag, phase = signal.bode(sys, w)          # mag in dB, phase in degrees
        phase = phase - np.degrees(theta * w)        # dead time: phase only

        # Margins with python-control (Pade handles the dead time)
        num_p, den_p = ct.pade(theta, 1)
        gol = ct.tf([Kc * K], [tau, 1.0]) * ct.tf(num_p, den_p)
        gm, pm, w_pc, w_gc = ct.margin(gol)          # gm is a ratio, pm in degrees
        gm_db = 20 * np.log10(gm)
        Ku = Kc * gm                                 # ultimate controller gain
        Pu = 2 * np.pi / w_pc                        # ultimate period (s)
        '''

    concepts = mo.md(
        r"""
        # 🔗 Code ↔ Concepts: how the Python *is* the theory

        Every line that computes something on Tab 1 is one formula from class.
        Read them side by side:

        | Concept / formula | What it means | Python code that does it |
        |---|---|---|
        | Transfer function $G(s)=\dfrac{\text{num}(s)}{\text{den}(s)}$ | The process model itself | `num, den` coefficient lists, e.g. `[K]`, `[tau, 1.0]` |
        | Frequency substitution $s = j\omega$ | Evaluate the model on the imaginary axis | `s = 1j * w` |
        | Complex response $G(j\omega)$ | One complex number per frequency | `Gjw = np.polyval(num, s) / np.polyval(den, s)` |
        | Magnitude (dB): $20\log_{10}\lvert G(j\omega)\rvert$ | Amplification at each $\omega$ (rad/s) | `mag_db = 20 * np.log10(np.abs(Gjw))` |
        | Phase (°): $\angle G(j\omega)$ | Lag at each $\omega$, in degrees | `phase_deg = np.degrees(np.unwrap(np.angle(Gjw)))` — `unwrap` stops the phase jumping from $-180°$ to $+180°$ |
        | Dead time $e^{-\theta s}$ | Phase $-\theta\omega$, magnitude unchanged | `phase_deg = phase_deg - np.degrees(theta * w)` |
        | FOPDT: $G(s)=\dfrac{K e^{-\theta s}}{\tau s+1}$ | The most-used process model in industry | `num=[K], den=[tau, 1.0]`, plus `theta` above |
        | Second-order: $G(s)=\dfrac{K}{\tau^2 s^2+2\zeta\tau s+1}$ | Damping $\zeta$ (–) sets overshoot / resonance | `den=[tau*tau, 2*zeta*tau, 1.0]` |
        | Gain crossover: $\lvert G(j\omega_{gc})\rvert = 0$ dB | Where the loop gain is exactly 1 | `find_crossing(w, mag_db, 0.0)` |
        | Phase crossover: $\angle G(j\omega_{pc}) = -180°$ | Where feedback becomes positive | `find_crossing(w, phase_deg, -180.0)` |
        | Gain margin: $GM = -\lvert G(j\omega_{pc})\rvert_{dB}$ | Gain headroom, in dB | `gm_db = -mag_at_pc` |
        | Phase margin: $PM = 180° + \angle G(j\omega_{gc})$ | Phase headroom, in degrees | `pm_deg = 180.0 + phase_at_gc` |

        ### Worked trace — try this yourself

        1. On Tab 1, pick **FOPDT** and set $\theta = 0$ s. Note the phase plot.
        2. Raise $\theta$ to 1.5 s. Only the phase plot moves — find the one line
           in the table above that explains why (dead time touches phase only).
        3. Now raise $K$. Only the magnitude plot moves up, $\omega_{gc}$ slides
           right into worse phase, and $PM$ shrinks — that is the
           `mag_db` line plus the $PM$ formula working together.
        """
    )

    if preset.value == "First-Order":
        _active = [k_slider, tau_slider]
    elif preset.value in ("Second-Order", "Heat Exchanger + Valve Dynamics (Second-Order + Dead Time)"):
        _active = [k_slider, tau_slider, theta_slider, zeta_slider]
    elif preset.value == "Lead-Lag":
        _active = [k_slider, tau_slider, tau2_slider, theta_slider]
    elif preset.value == "Custom transfer function":
        _active = [num_text, den_text, theta_slider]
    else:
        _active = [k_slider, tau_slider, theta_slider]
    controls_list = [preset, kc_slider] + _active + [asym_toggle]

    design_rules = mo.md(
        r"""
        ## Practical design rules and tuning reference

        | Design target | What it buys you | Trade-off in the plant |
        |---|---|---|
        | Gain margin at least 6–10 decibels (a factor of 2–3 in gain) | The loop survives the real process gain being quite different from the model | Very large gain margins usually mean a sluggish, detuned loop |
        | Phase margin about 45–60 degrees | Well-damped setpoint tracking, modest overshoot | Higher phase margin = slower disturbance rejection |
        | Phase margin at least 30 degrees | Minimum for acceptable ringing | Below this, valve wear and oscillation upset downstream units |
        | Phase margin below 0 degrees | — | Unstable: do not close the loop at this gain |

        The Ziegler–Nichols and Tyreus–Luyben controller settings computed from
        your current ultimate gain and ultimate period are shown in the margins
        table above. Tyreus–Luyben is the more conservative of the two and is
        usually the safer starting point for processes with significant dead time.
        """
    )

    tab1 = mo.vstack(
        [
            intro,
            mo.md(
                "<div style='background:linear-gradient(90deg,#EC4899,#A855F7);color:white;"
                "padding:12px 18px;border-radius:10px;font-size:1.6em;font-weight:900;"
                "margin:20px 0 10px 0'>📈 Annotated example (static diagram)</div>"
            ),
            static_fig,
            mo.md(
                "Above: the pink band is magnitude above 0 dB, the lower band is phase below −180° — "
                "if both crossovers land badly, those bands are where instability lives."
            ),
            fig_dt,
            mo.md(
                """
                <div style='background:linear-gradient(90deg,#EC4899,#A855F7);color:white;padding:12px 18px;border-radius:10px;font-size:1.6em;font-weight:900;margin:20px 0 10px 0'>🎛️ Interactive explorer — try it live</div>

                Pick a process model (or enter your own transfer function), move the
                sliders, and watch the Bode plot, the crossovers, and the margins
                update instantly. All frequencies are in **rad/s**, magnitude in **dB**,
                phase in **degrees (°)**.
                """
            ),
            mo.vstack(controls_list),
            live_fig,
            mo.md(metrics_md),
            mo.md("## Closed-loop step response — what the margins feel like"),
            mo.md(
                "A phase margin near 45–60 degrees gives the smooth, well-damped rise below. "
                "Push the controller gain up until the phase margin falls under about 20 degrees and "
                "watch the response ring; past 0 degrees it diverges. Note that with proportional-only control the response settles below the setpoint — that steady-state offset is exactly why real controllers add integral action. The dead time is included "
                "through a first-order Padé approximation."
            ),
            step_fig,
            design_rules,
            mo.md(
                """
                ---

                <div style='background:linear-gradient(90deg,#EC4899,#A855F7);color:white;padding:12px 18px;border-radius:10px;font-size:1.6em;font-weight:900;margin:20px 0 10px 0'>✏️ Practice quiz</div>

                Test yourself — feedback and your score update as you answer.
                """
            ),
            q1,
            q2,
            q3,
            q4,
            mo.md(quiz_feedback),
        ]
    )

    tab2 = mo.vstack(
        [
            mo.md(
                "# 💻 Code\n\nThis is the Python backing every plot and number on Tab 1 "
                "(the full, runnable source is `bode_app.py` in the GitHub repo)."
            ),
            mo.ui.code_editor(value=code_text, language="python", disabled=True),
            mo.md("### Same calculations with `scipy.signal` and `python-control`"),
            mo.ui.code_editor(value=scipy_text, language="python", disabled=True),
        ]
    )

    tab3 = mo.vstack([concepts, mo.md(metrics_md)])

    tabs = mo.ui.tabs(
        {
            "📚 Learn & Explore": tab1,
            "💻 Code": tab2,
            "🔗 Code ↔ Concepts": tab3,
        }
    )
    return (tabs,)


@app.cell(hide_code=True)
def _(tabs):
    tabs
    return


if __name__ == "__main__":
    app.run()
