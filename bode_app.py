import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bode Plots & Stability Margins")


@app.cell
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
        LIGHT_PINK,
        MAGENTA,
        PINK,
        PURPLE,
        VIOLET,
        mo,
        np,
        plt,
    )


@app.cell
def _(MAGENTA, PINK, PURPLE, VIOLET, np, plt):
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

    def make_bode_fig(w, mag_db, phase_deg, w_gc, w_pc, title):
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        axm, axp = axes
        # Stability shading: magnitude above 0 dB (pink), phase below -180 deg (magenta tint)
        axm.axhspan(0, max(60, mag_db.max() + 10), color=PINK, alpha=0.10)
        axp.axhspan(-540, -180, color=MAGENTA, alpha=0.10)
        axm.semilogx(w, mag_db, color=PINK, lw=2.5, label="Magnitude")
        axm.axhline(0, color=VIOLET, lw=1.2, ls="--")
        axp.semilogx(w, phase_deg, color=PURPLE, lw=2.5, label="Phase")
        axp.axhline(-180, color=MAGENTA, lw=1.2, ls="--")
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
        axm.set_ylabel("Magnitude (dB)")
        axp.set_ylabel("Phase (degrees, °)")
        axp.set_xlabel("Frequency ω (rad/s)")
        axm.set_title(title, color=VIOLET, fontsize=12, weight="bold")
        axm.legend(loc="best")
        axp.legend(loc="best")
        fig.tight_layout()
        return fig

    return bode_response, find_crossing, make_bode_fig, margins


@app.cell
def _(mo):
    preset = mo.ui.dropdown(
        options=[
            "First-Order",
            "First-Order + Dead Time (FOPDT)",
            "Second-Order",
            "Integrating",
            "Lead-Lag",
            "Custom transfer function",
        ],
        value="First-Order + Dead Time (FOPDT)",
        label="Process model",
    )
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
        den_text,
        k_slider,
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


@app.cell
def _(
    bode_response,
    den_text,
    k_slider,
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

    w = np.logspace(-2, 2, 800)
    _Gjw, mag_db, phase_deg = bode_response(num, den, th, w)
    w_gc, w_pc, gm_db, pm_deg = margins(w, mag_db, phase_deg)

    if gm_db is None and pm_deg is None:
        verdict = "No crossover found in 0.01–100 rad/s — margins are effectively infinite for this range."
        verdict_colour = "#7C3AED"
    elif (gm_db is None or gm_db > 0) and (pm_deg is None or pm_deg > 0):
        if (pm_deg is not None and pm_deg < 30) or (gm_db is not None and gm_db < 6):
            verdict = "Stable, but with small margins — expect oscillatory, fragile behaviour. Rules of thumb: PM ≥ 30–45° and GM ≥ 6 dB."
            verdict_colour = "#DB2777"
        else:
            verdict = "Stable with healthy margins — the closed loop should be well damped and robust."
            verdict_colour = "#7C3AED"
    else:
        verdict = "Unstable (or on the edge): a negative gain or phase margin means the closed loop will not settle."
        verdict_colour = "#BE185D"

    def fmt(val, unit):
        return "— (no crossover)" if val is None else f"{val:.2f} {unit}"

    metrics_md = (
        "## 📊 Live stability margins\n\n"
        "| Quantity | Symbol | Value |\n"
        "|---|---|---|\n"
        f"| Gain crossover frequency | ω_gc | {fmt(w_gc, 'rad/s')} |\n"
        f"| Phase crossover frequency | ω_pc | {fmt(w_pc, 'rad/s')} |\n"
        f"| Gain margin | GM | {fmt(gm_db, 'dB')} |\n"
        f"| Phase margin | PM | {fmt(pm_deg, '°')} |\n\n"
        f"**Model:** {tf_latex} &nbsp;•&nbsp; K = {K} (–), τ = {tau} s, θ = {th} s, ζ = {zeta} (–)\n\n"
        f"<span style='color:{verdict_colour}'><strong>Verdict: {verdict}</strong></span>\n\n"
        f"{parse_error}"
    )
    return mag_db, metrics_md, phase_deg, w, w_gc, w_pc


@app.cell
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


@app.cell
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


@app.cell
def _(mag_db, make_bode_fig, phase_deg, preset, w, w_gc, w_pc):
    live_fig = make_bode_fig(
        w,
        mag_db,
        phase_deg,
        w_gc,
        w_pc,
        f"Live Bode plot — {preset.value}",
    )
    return (live_fig,)


@app.cell
def _(q1, q2, q3, q4):
    _answers = {"q1": "60 degrees", "q2": "pm_down", "q3": "gm_def", "q4": "stable"}
    _given = {"q1": q1.value, "q2": q2.value, "q3": q3.value, "q4": q4.value}
    _score = sum(1 for _k in _answers if _given[_k] == _answers[_k])
    _done = sum(1 for _v in _given.values() if _v is not None)
    if _done == 0:
        quiz_feedback = "Answer the questions above — your score and explanations will appear here as you go."
    else:
        quiz_feedback = (
            f"**Score so far: {_score} / {_done} answered** ({_score} / 4 total)\n\n"
            "- Question 1: Phase margin = 180 degrees + the phase at the gain crossover frequency = 180 degrees + (minus 120 degrees) = **60 degrees**.\n"
            "- Question 2: Dead time adds phase lag and changes magnitude **not at all**, so the phase margin falls.\n"
            "- Question 3: The gain margin is read at the phase crossover frequency: how much gain, in decibels, can be added before instability.\n"
            "- Question 4: A gain margin of 8 decibels and a phase margin of 45 degrees are both positive and meet the usual rules of thumb — **stable and reasonably robust**."
        )
    return (quiz_feedback,)


@app.cell
def _(
    den_text,
    fig_dt,
    k_slider,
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
            preset,
            mo.hstack([k_slider, tau_slider, tau2_slider]),
            mo.hstack([theta_slider, zeta_slider]),
            num_text,
            den_text,
            live_fig,
            mo.md(metrics_md),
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


@app.cell
def _(tabs):
    tabs
    return


if __name__ == "__main__":
    app.run()
