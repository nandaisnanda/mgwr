"""
Simulation study for pysal/mgwr issue #172.

Compares null schemes for H0 "beta_j is constant over space" in a Gaussian GWR
(adaptive bisquare kernel). The bandwidth is selected once on the observed data
(AICc) and then held fixed. The statistic is the SD of the beta_j surface and
p = (count + 1) / (m + 1), with a rejection at p <= ALPHA.

Schemes
-------
A         permute coordinates, refit.
B_raw     Freedman-Lane: permute the residuals of the null model, add them to
          the null fitted values, refit.
B_df      as B_raw, residuals rescaled by sqrt(n / df) before permuting.
C         as B, residuals drawn from N(0, RSS / df).
B_oracle  as B, with the true H0 mean surface and the true errors.
C_oracle  as C, with the true H0 mean surface and the true sigma.

B_raw, B_df and C use a mixed (semiparametric) GWR null model: beta_j global,
all other terms local at the fixed bandwidth, fitted in closed form
(Fotheringham, Brunsdon & Charlton 2002, Geographically Weighted Regression).
With S the GWR hat matrix of the local terms and R = I - S,

    beta_j = (u'R y) / (u'u),  u = R x_j
    S0     = S + u u'R / (u'u),  Q = I - S0,  df = tr(Q'Q)

C_oracle draws from the same conditional distribution as the observed data
under H0. Its size can differ from ALPHA only through Monte Carlo error and
through the fact that the bandwidth was selected on the observed y. A size near
ALPHA therefore does not tell smoothing bias and confounding apart. The columns
`leak_true` and `leak_fit` do: they hold the SD of the beta_j surface that the
GWR returns for a noise-free true (resp. fitted) H0 mean surface. Both are 0
when nothing leaks into beta_j.

Examples
--------
python studies/gh172/sim.py --check-mre
python studies/gh172/sim.py --quick
python studies/gh172/sim.py --replicates 1000 --permutations 199 --jobs 8
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW

HERE = Path(__file__).resolve().parent
ALPHA = 0.05
SEED = 20260729
BETA = np.array([1.0, -0.8, 0.5, -0.3])
K = len(BETA) + 1
SIGMA = 1.0
CORR_RANGE = 20.0  # range of the exponential covariance for smooth covariates
SCHEMES = ("A", "B_raw", "B_df", "C", "B_oracle", "C_oracle")


# ------------------------------------------------------------------ GWR pieces
def kernel_weights(coords, bw):
    """Adaptive bisquare weights, row i holds the weights of location i."""
    d = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    h = np.partition(d, int(bw) - 1, axis=1)[:, int(bw) - 1] * 1.0000001
    w = (1 - (d / h[:, None]) ** 2) ** 2
    w[d >= h[:, None]] = 0.0
    return w


def coef_maps(X, W):
    """(n, k, n) array M with beta(location i) = M[i] @ y."""
    XtW = W[:, None, :] * X.T[None]
    return np.linalg.solve(XtW @ X, XtW)


def null_model(X, W, y, j):
    """Closed-form mixed GWR with beta_j global: fitted values, resid, df."""
    n = len(y)
    Z, x = np.delete(X, j, axis=1), X[:, j]
    R = np.eye(n) - np.einsum("ik,ikn->in", Z, coef_maps(Z, W))
    u = R @ x
    Q = R - np.outer(u, u @ R) / (u @ u)
    resid = Q @ y
    return y - resid, resid, np.sum(Q**2)


def select_bw(coords, X1, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Sel_BW(coords, y[:, None], X1[:, 1:], n_jobs=1).search()


# -------------------------------------------------------------------------- DGP
def make_coords(n, kind, rng):
    """`grid`: regular grid on [0, 100]^2, last cells dropped if n needs it.
    `random`: uniform on [0, 100]^2, as in the script posted in #172."""
    if kind == "random":
        return rng.uniform(0, 100, size=(n, 2))
    ny = int(np.floor(np.sqrt(n)))
    nx = int(np.ceil(n / ny))
    gx, gy = (np.arange(nx) + 0.5) * 100 / nx, (np.arange(ny) + 0.5) * 100 / ny
    return np.array([(a, b) for a in gx for b in gy])[:n]


def make_data(cfg, rep):
    """One dataset. Every scenario reuses the same raw draws for a given rep."""
    rng = np.random.default_rng([cfg["seed"], rep, 0])
    n = cfg["n"]
    coords = make_coords(n, cfg["coords"], rng)
    X = rng.normal(size=(n, K - 1))
    eps = rng.normal(0, SIGMA, size=n)
    if cfg["covariates"] == "smooth":
        d = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
        cov = np.exp(-d / CORR_RANGE) + 1e-8 * np.eye(n)
        X = np.linalg.cholesky(cov) @ X
    shape = np.sin(coords[:, 0] / 25) + np.cos(coords[:, 1] / 25)
    b = np.column_stack([cfg["strength"] * shape, np.tile(BETA, (n, 1))])
    if cfg["scenario"] == "power":
        b[:, 1] += cfg["power_amp"] * np.sin(coords.sum(axis=1) / 50)
    X1 = np.column_stack([np.ones(n), X])
    return coords, X1, b, eps, shape


# ------------------------------------------------------------------- replicate
def run_replicate(cfg, rep):
    coords, X1, b, eps, shape = make_data(cfg, rep)
    n, m = cfg["n"], cfg["permutations"]
    mu = (X1 * b).sum(axis=1)
    y = mu + eps

    t0 = time.perf_counter()
    bw = select_bw(coords, X1, y)
    W = kernel_weights(coords, bw)
    M = coef_maps(X1, W)
    obs = np.einsum("ikn,n->ik", M, y).std(axis=0)
    sec = {"bw": time.perf_counter() - t0}

    # draws shared by all schemes
    rng_p = np.random.default_rng([cfg["seed"], rep, 1])
    perms = np.array([rng_p.permutation(n) for _ in range(m)])
    z = np.random.default_rng([cfg["seed"], rep, 2]).normal(size=(n, m))

    count = {s: np.zeros(K, dtype=int) for s in SCHEMES}
    t0 = time.perf_counter()
    for p in perms:  # moving rows of (X, y) over fixed sites = permuting coords
        sd = np.einsum("ikn,n->ik", coef_maps(X1[p], W), y[p]).std(axis=0)
        count["A"] += sd >= obs
    sec["A"] = time.perf_counter() - t0

    leak_true, leak_fit = np.zeros(K), np.zeros(K)
    for s in SCHEMES[1:]:
        sec[s] = 0.0
    for j in range(K):
        Mj = M[:, j, :]
        t0 = time.perf_counter()
        fit, res, df = null_model(X1, W, y, j)
        t_null = time.perf_counter() - t0
        mu0 = mu - X1[:, j] * (b[:, j] - b[:, j].mean())
        null_data = {
            "B_raw": lambda: (fit, res[perms].T),
            "B_df": lambda: (fit, res[perms].T * np.sqrt(n / df)),
            "C": lambda: (fit, z * np.sqrt(res @ res / df)),
            "B_oracle": lambda: (mu0, eps[perms].T),
            "C_oracle": lambda: (mu0, z * SIGMA),
        }
        for s, draw in null_data.items():
            t0 = time.perf_counter()
            base, E = draw()
            sd = ((Mj @ base)[:, None] + Mj @ E).std(axis=0)
            count[s][j] = np.sum(sd >= obs[j])
            sec[s] += time.perf_counter() - t0
            if not s.endswith("oracle"):
                sec[s] += t_null
        leak_true[j] = (Mj @ mu0).std()
        leak_fit[j] = (Mj @ fit).std()

    rows = []
    for j in range(K):
        r = 0.0 if j == 0 else np.corrcoef(X1[:, j], shape)[0, 1]
        rows.append(
            {
                "rep": rep,
                "term": "Intercept" if j == 0 else f"X{j}",
                "bw": float(bw),
                "corr_x_intercept": np.nan if j == 0 else r,
                "obs_sd": obs[j],
                "leak_true": leak_true[j],
                "leak_fit": leak_fit[j],
                **{f"p_{s}": (count[s][j] + 1) / (m + 1) for s in SCHEMES},
                **{f"sec_{s}": v for s, v in sec.items()},
            }
        )
    return rows


# ------------------------------------------------------------------ aggregation
def summarise(raw, cfg, wall):
    """Long table: one row per term (and slope mean) and scheme."""
    const = ["X1", "X2", "X3", "X4"]
    if cfg["scenario"] == "power":
        const = const[1:]
    groups = [(t, [t]) for t in ["Intercept", "X1", "X2", "X3", "X4"]]
    groups.append(("constant_slopes", const))
    out = []
    for label, terms in groups:
        sub = raw[raw.term.isin(terms)]
        for s in SCHEMES:
            # per-replicate mean first, so the SE respects shared datasets
            rej = (sub[f"p_{s}"] <= ALPHA).groupby(sub.rep).mean()
            out.append(
                {
                    **{
                        k: cfg[k]
                        for k in (
                            "scenario",
                            "coords",
                            "covariates",
                            "strength",
                            "n",
                            "replicates",
                            "permutations",
                            "seed",
                        )
                    },
                    "power_amp": cfg["power_amp"] * (cfg["scenario"] == "power"),
                    "term": label,
                    "scheme": s,
                    "reject": rej.mean(),
                    "mc_se": rej.std(ddof=1) / np.sqrt(len(rej)),
                    "mean_bw": raw.bw.mean(),
                    "mean_corr": sub.corr_x_intercept.mean(),
                    "mean_abs_corr": sub.corr_x_intercept.abs().mean(),
                    "obs_sd": sub.obs_sd.mean(),
                    "leak_true": sub.leak_true.mean(),
                    "leak_fit": sub.leak_fit.mean(),
                    "sec_per_rep": raw[f"sec_{s}"].mean(),
                    "wall_sec": wall,
                }
            )
    return pd.DataFrame(out)


def run_config(cfg, jobs):
    t0 = time.perf_counter()
    chunks = Parallel(n_jobs=jobs)(
        delayed(run_replicate)(cfg, r) for r in range(cfg["replicates"])
    )
    wall = time.perf_counter() - t0
    raw = pd.DataFrame(itertools.chain.from_iterable(chunks))
    for k in ("scenario", "coords", "covariates", "strength"):
        raw[k] = cfg[k]
    return raw, summarise(raw, cfg, wall)


def report(tab):
    c = tab.iloc[0]
    print(
        f"\n{c.scenario} | {c.coords} | {c.covariates} X | strength {c.strength:g}"
        f" | n={c.n} R={c.replicates} m={c.permutations}"
        f" | mean bw {c.mean_bw:.1f} | {c.wall_sec:.0f}s"
    )
    piv = {}
    for s, g in tab.groupby("scheme", sort=False):
        piv[s] = [f"{a:5.1%} ({b:.1%})" for a, b in zip(g.reject, g.mc_se)]
    g = tab[tab.scheme == "A"]
    df = pd.DataFrame(piv, index=g.term.values)
    for col in ("mean_corr", "mean_abs_corr", "obs_sd", "leak_true", "leak_fit"):
        df[col] = g[col].round(3).values
    print(df.to_string(), flush=True)


# ------------------------------------------------------------ check against #172
def check_mre():
    """Scheme A on the exact seed, draws and settings of the script in #172,
    once with mgwr's GWR class and once with the code above."""
    N, REPS, ITERS = 100, 20, 99
    rng = np.random.default_rng(SEED)
    cnt = {"mgwr": np.zeros((REPS, K)), "sim.py": np.zeros((REPS, K))}
    for r in range(REPS):
        coords = rng.uniform(0, 100, size=(N, 2))
        X = rng.normal(size=(N, K - 1))
        ic = 2 * np.sin(coords[:, 0] / 25) + 2 * np.cos(coords[:, 1] / 25)
        y = ic + X @ BETA + rng.normal(0, 1, size=N)
        X1 = np.column_stack([np.ones(N), X])
        bw = select_bw(coords, X1, y)
        W = kernel_weights(coords, bw)

        def sd_mgwr(c):
            gwr = GWR(c, y[:, None], X, bw, kernel="bisquare", fixed=False, n_jobs=1)
            return gwr.fit().params.std(axis=0)

        obs_m = sd_mgwr(coords)
        obs_s = np.einsum("ikn,n->ik", coef_maps(X1, W), y).std(axis=0)
        for _ in range(ITERS):
            p = rng.permutation(N)
            cnt["mgwr"][r] += sd_mgwr(coords[p]) >= obs_m
            # #172 moves coordinates; the same null moves the data the other way
            q = np.argsort(p)
            sd = np.einsum("ikn,n->ik", coef_maps(X1[q], W), y[q]).std(axis=0)
            cnt["sim.py"][r] += sd >= obs_s
    print(f"counts identical: {np.array_equal(cnt['mgwr'], cnt['sim.py'])}")
    for k, v in cnt.items():
        p = (v + 1) / (ITERS + 1)
        print(
            f"{k:8s} slopes p<0.05: {(p[:, 1:] < 0.05).mean():.1%}"
            f"   p<=0.05: {(p[:, 1:] <= 0.05).mean():.1%}"
            f"   intercept p<=0.05: {(p[:, 0] <= 0.05).mean():.0%}"
        )


def main():
    ap = argparse.ArgumentParser(description="Null schemes study for #172")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--permutations", type=int, default=199)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--scenarios", nargs="+", default=["size", "power"])
    ap.add_argument("--coords", nargs="+", default=["grid"])
    ap.add_argument("--covariates", nargs="+", default=["iid", "smooth"])
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.0, 1.0, 2.0])
    ap.add_argument("--power-amp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--quick", action="store_true", help="200 reps, m=99, size only")
    ap.add_argument("--check-mre", action="store_true", help="verify A against #172")
    a = ap.parse_args()
    if a.check_mre:
        return check_mre()
    if a.quick:
        a.replicates, a.permutations, a.scenarios = 200, 99, ["size"]
        a.strengths, a.out = [0.0, 2.0], None

    raws, tabs = [], []
    for sc, co, cv, st in itertools.product(
        a.scenarios, a.coords, a.covariates, a.strengths
    ):
        cfg = {
            "scenario": sc,
            "coords": co,
            "covariates": cv,
            "strength": st,
            "n": a.n,
            "replicates": a.replicates,
            "permutations": a.permutations,
            "power_amp": a.power_amp,
            "seed": a.seed,
        }
        raw, tab = run_config(cfg, a.jobs)
        report(tab)
        raws.append(raw)
        tabs.append(tab)
        if a.out is not None:  # save as we go
            pd.concat(tabs).to_csv(a.out, index=False)
            pd.concat(raws).to_csv(a.out.with_name(f"{a.out.stem}_replicates.csv.gz"), index=False)


if __name__ == "__main__":
    main()
