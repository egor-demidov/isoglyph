import numpy as np

def cosine_similarity_mixture(x, I1, I2, Ie, eps=1e-15):
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)
    Ie = np.asarray(Ie, dtype=float)

    delta = I1 - I2
    v = I2 + x * delta

    nv = np.linalg.norm(v)
    ne = np.linalg.norm(Ie)

    if nv < eps or ne < eps:
        raise ValueError("Norm too small.")

    return np.dot(v, Ie) / (nv * ne)


def cosine_derivatives(x, I1, I2, Ie, eps=1e-15):
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)
    Ie = np.asarray(Ie, dtype=float)

    delta = I1 - I2
    v = I2 + x * delta

    nv2 = np.dot(v, v)
    nv = np.sqrt(nv2)
    ne = np.linalg.norm(Ie)

    if nv < eps or ne < eps:
        raise ValueError("Norm too small.")

    a = np.dot(v, Ie)         # v · Ie
    b = np.dot(v, delta)      # v · delta
    d = np.dot(delta, Ie)     # delta · Ie
    delta2 = np.dot(delta, delta)

    c = a / (nv * ne)

    dc = (d * nv2 - a * b) / (nv**3 * ne)

    d2c = (a * (3 * b**2 - delta2 * nv2) - 3 * d * b * nv2) / (nv**5 * ne)

    return c, dc, d2c


def optimize_mixture_fraction(
    I1,
    I2,
    Ie,
    x0=0.5,
    bounds=(0.0, 1.0),
    tol=1e-10,
    max_iter=50,
    eps=1e-15,
):
    """
    Maximize cosine similarity c(x) over x in [bounds[0], bounds[1]]
    using safeguarded Newton iterations.

    Returns
    -------
    x_best : float
    c_best : float
    info : dict
    """
    lo, hi = bounds
    x = float(np.clip(x0, lo, hi))

    def c_only(x):
        return cosine_similarity_mixture(x, I1, I2, Ie, eps=eps)

    history = []

    for it in range(max_iter):
        c, dc, d2c = cosine_derivatives(x, I1, I2, Ie, eps=eps)
        history.append((x, c, dc, d2c))

        # Converged by slope
        if abs(dc) < tol:
            break

        # If curvature is too small, take a small gradient step instead
        if abs(d2c) < eps:
            step = 0.1 * np.sign(dc)
            x_new = x + step
        else:
            x_new = x - dc / d2c

        # Clamp to bounds
        x_new = float(np.clip(x_new, lo, hi))

        # If Newton step did not improve, try backtracking
        c_curr = c
        c_new = c_only(x_new)

        if c_new < c_curr:
            improved = False
            step_scale = 0.5
            for _ in range(20):
                trial = x + step_scale * (x_new - x)
                trial = float(np.clip(trial, lo, hi))
                c_trial = c_only(trial)
                if c_trial >= c_curr:
                    x_new = trial
                    c_new = c_trial
                    improved = True
                    break
                step_scale *= 0.5

            # If still not improved, try a tiny gradient-ascent step
            if not improved:
                grad_step = 0.01 * np.sign(dc)
                trial = float(np.clip(x + grad_step, lo, hi))
                c_trial = c_only(trial)
                if c_trial > c_curr:
                    x_new = trial
                    c_new = c_trial
                else:
                    break

        # Converged by step size
        if abs(x_new - x) < tol:
            x = x_new
            break

        x = x_new

    # Also check endpoints in case the optimum lies on boundary
    candidates = [lo, x, hi]
    vals = [c_only(xx) for xx in candidates]
    idx = int(np.argmax(vals))

    x_best = candidates[idx]
    c_best = vals[idx]

    info = {
        "iterations": len(history),
        "history": history,
        "converged": len(history) < max_iter,
    }

    return x_best, c_best, info
