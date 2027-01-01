"""Epidemic models of news: SI, SIR, SIS and SIRS in one function.

S = has not heard, I = has heard and is spreading it, R = has lost interest.
"""
import numpy as np


def simulate(beta, gamma=0.0, xi=0.0, i0=0.01, steps=120, kind="SIR"):
    """Return shares (S, I, R, ever_heard), each with `steps` values.

    beta: spreading rate, gamma: rate of losing interest,
    xi: rate at which R becomes S again (SIRS only).
    `ever_heard` counts first-time hearings only for SI and SIR. For SIS and
    SIRS people can hear twice, so it is NaN there.
    """
    kind = kind.upper()
    if kind not in ("SI", "SIR", "SIS", "SIRS"):
        raise ValueError(f"unknown model {kind!r}")
    if kind == "SI":
        gamma = 0.0
    s, i, r = 1.0 - i0, i0, 0.0
    out = np.empty((steps, 4))
    for t in range(steps):
        out[t] = s, i, r, (1.0 - s if kind in ("SI", "SIR") else np.nan)
        new = s * (1.0 - np.exp(-beta * i))
        lost = i * (1.0 - np.exp(-gamma))
        back = r * (1.0 - np.exp(-xi)) if kind == "SIRS" else 0.0
        if kind == "SIS":
            s, i = s - new + lost, i + new - lost
        else:
            s, i, r = s - new + back, i + new - lost, r + lost - back
    return out.T


def heard_curves(beta, gamma, i0, steps):
    """Cumulative share that has heard, for arrays of parameters (SIR).

    Returns shape (n_params, steps).
    """
    beta, gamma, i0 = np.broadcast_arrays(*map(np.asarray, (beta, gamma, i0)))
    s, i = 1.0 - i0, i0.astype(float)
    out = np.empty((beta.size, steps))
    for t in range(steps):
        out[:, t] = 1.0 - s
        new = s * (1.0 - np.exp(-beta * i))
        s, i = s - new, i + new - i * (1.0 - np.exp(-gamma))
    return out
