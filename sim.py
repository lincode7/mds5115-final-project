"""Discrete-event simulator for the dual-queue priority extension.

Implements `docs/final_project_simulation.md`:
  - Two independent Poisson arrival streams (app / dine-in).
  - One non-preemptive kitchen, Exp(mu) prep time (mu = 1/min).
  - Policies (first arg `c`, numeric param `s_count`):
      None           FCFS across the two queue heads            "FCFS"
      "app"/"dine"   window-capped priority for c, cap s_count
                     of the S = 10 window; theta = 0.6 / 0.4    "app-cap{s}/10"
      "prop"         proportional quota: serve the class that is furthest
                     behind its arrival share p_app:(1-p_app)   "prop-quota"
      "thresh"       app admission control: arriving app orders are
                     rejected while the app waiting queue >= s_count
                     (platform overload circuit-breaker); dispatch FCFS
                                                                "app-thresh{s}"
      "dine_protect" dine-in backlog protection: serve dine-in first
                     while its waiting queue >= s_count, else FCFS
                                                                "dine-protect{s}"
  - Predictor snapshot at each app order's arrival A_i, *before* it joins.

LES feature (fixed 2026-11-30, paper-consistent): the platform only sees the
app-side event stream — every app service start emits B, every app completion
emits C. Hence "the in-service order is an app order" holds exactly when a B
has been observed with no C since (single non-preemptive kitchen); its elapsed
service time is then visible and LES = age + 1 (cooking constant). When the
kitchen is idle or cooking an invisible dine-in order, no service age is
observable and LES = 0. The pre-fix definition (wait of the last app order
that started + 1) is kept as `les_old` for a paired ablation.

Pilot scale (final design: 10k warm-up / 1k app labels / 30 paths per env):
  3,000 warm-up orders, 600 app labels per path, 12 paths per environment.
"""
from collections import deque
import numpy as np

MU = 1.0
S_WINDOW = 10
THETA_PRIOR, THETA_NONPRIOR = 0.6, 0.4
CAPPED_POLICIES = ("app", "dine")            # window-capped priority family

VIS_FEATURES = [
    "n_open_app", "n_wait_app", "head_wait", "les", "les_old", "hol", "rcs",
    "arr_5", "arr_15", "start_5", "ready_5",
    "gap1", "gap2", "gap3", "gap4", "gap5",
    "busy_flag", "last_start_flag", "last_ready_flag", "since_last_event",
    "hist_mean",
]
FULL_EXTRA = [
    "n_open_dine", "n_wait_dine", "n_open_all",
    "in_svc", "in_svc_elapsed", "in_svc_app",
    "m_open", "n_prior_cooked", "n_nonprior_cooked",
]
FEATURES = VIS_FEATURES + FULL_EXTRA   # full-state = visible + FULL_EXTRA


def policy_label(c, s_count):
    if c is None:
        return "FCFS"
    if c in CAPPED_POLICIES:
        return f"{c}-cap{s_count}/{S_WINDOW}"
    if c == "prop":
        return "prop-quota"
    if c == "thresh":
        return f"app-thresh{s_count}"
    if c == "dine_protect":
        return f"dine-protect{s_count}"
    raise ValueError(f"unknown policy {c!r}")


def simulate_path(rho, p_app, c, s_count, seed,
                  n_warmup=3000, n_app_labels=600, max_orders=60_000):
    """One path. c in {None,'app','dine'}; s_count in {7,3} (cap within S=10).

    Returns (feat_rows (n, d) float array, labels (n,) with T = ready - arrival,
    stats dict of post-warm-up sojourn summaries for internal checks).
    """
    rng = np.random.default_rng(seed)
    lam = {"app": rho * MU * p_app, "dine": rho * MU * (1 - p_app)}

    # arrival streams: per-channel cumulative Poisson times, extended on demand
    CH = 8192
    arr = {ch: np.cumsum(rng.exponential(1 / lam[ch], CH)) for ch in ("app", "dine")}
    pos = {"app": 0, "dine": 0}

    def ensure(ch):
        if pos[ch] >= len(arr[ch]):
            arr[ch] = np.concatenate(
                (arr[ch], np.cumsum(rng.exponential(1 / lam[ch], CH)) + arr[ch][-1]))

    def next_arrival():
        a, d = arr["app"][pos["app"]], arr["dine"][pos["dine"]]
        return ("app", a) if a <= d else ("dine", d)

    # state
    q = {"app": deque(), "dine": deque()}      # waiting: (a_time, oid)
    in_svc = None                              # (end, ch, a_time, start, oid)
    n_prior = n_nonprior = 0                   # cooked in current window
    k_prior = s_count if c is not None else 0
    k_nonprior = S_WINDOW - k_prior
    arrival_count = 0

    # app-visible traces (for features)
    ev = {"A": deque(), "B": deque(), "C": deque()}
    last_app_event_t = -1.0; last_kind = None
    last_app_arr = None
    gaps = deque(maxlen=5)
    last_start_wait = None                     # wait of last app order seen starting
    last_ready_T = None                        # sojourn of last app order seen ready
    ready_T = deque(maxlen=20); ready_sum = 0.0
    app_svc_start = None                       # start time of the VISIBLE app order
                                               # in service (set on B, cleared on C)
    served = {"app": 0, "dine": 0}             # services started, for prop quota
    n_rejected_app = 0                         # thresh policy: app arrivals rejected

    # outputs
    feat_rows, pending = [], {}
    labels = []
    stats = {"app": [], "dine": []}
    svc_sum = svc_n = 0        # app service durations (C-B, post-warmup) -> mu_hat

    def prune_ev(t):
        for dq in ev.values():
            while dq and dq[0] < t - 30.0:
                dq.popleft()

    def snapshot(t):
        """Features at A_i, state BEFORE the arriving order joins."""
        n_open_app = len(q["app"]) + (1 if in_svc and in_svc[1] == "app" else 0)
        n_wait_app = len(q["app"])
        head_wait = t - q["app"][0][0] if q["app"] else 0.0
        # LES, paper-consistent: age of the in-service order when that order is
        # app (a B with no C since, single non-preemptive kitchen), else 0 —
        # the start time of an invisible dine-in order is not observable.
        les = (t - app_svc_start + 1.0) if app_svc_start is not None else 0.0
        les_old = (last_start_wait + 1.0) if last_start_wait is not None else 0.0
        hol = (head_wait + 1.0) if q["app"] else 0.0
        rcs = last_ready_T if last_ready_T is not None else 0.0
        arr_5 = sum(1 for x in ev["A"] if x >= t - 5.0)
        arr_15 = sum(1 for x in ev["A"] if x >= t - 15.0)
        st_5 = sum(1 for x in ev["B"] if x >= t - 5.0)
        rd_5 = sum(1 for x in ev["C"] if x >= t - 5.0)
        g = list(gaps)[::-1] + [0.0] * 5
        busy = 1.0 if (in_svc and in_svc[1] == "app") else 0.0
        hist = ready_sum / len(ready_T) if ready_T else 0.0
        vis = [float(n_open_app), float(n_wait_app), head_wait, les, les_old,
               hol, rcs,
               float(arr_5), float(arr_15), float(st_5), float(rd_5),
               g[0], g[1], g[2], g[3], g[4], busy,
               1.0 if last_kind == "B" else 0.0,
               1.0 if last_kind == "C" else 0.0,
               t - last_app_event_t if last_app_event_t >= 0 else 0.0, hist]
        n_open_dine = len(q["dine"]) + (1 if in_svc and in_svc[1] == "dine" else 0)
        full = [float(n_open_dine), float(len(q["dine"])),
                float(n_open_app + n_open_dine),
                1.0 if in_svc else 0.0,
                (t - in_svc[3]) if in_svc else 0.0,
                1.0 if (in_svc and in_svc[1] == "app") else 0.0,
                float(S_WINDOW - (n_prior + n_nonprior)),
                float(n_prior), float(n_nonprior)]
        return vis + full

    def fcfs_pick():
        return "app" if (q["app"] and (not q["dine"]
                         or q["app"][0][0] <= q["dine"][0][0])) else "dine"

    def pick(t):
        """Channel whose head the kitchen takes at a free moment t, or None."""
        if not q["app"] and not q["dine"]:
            return None
        if c is None or c == "thresh":
            # FCFS across the two heads ("thresh" throttles app arrivals
            # instead of reordering the kitchen)
            return fcfs_pick()
        if c == "prop":
            # proportional quota: serve the class furthest behind its arrival
            # share p_app : (1 - p_app); ties resolved FCFS (app first)
            ca = served["app"] / p_app if q["app"] else np.inf
            cd = served["dine"] / (1.0 - p_app) if q["dine"] else np.inf
            return "app" if ca <= cd else "dine"
        if c == "dine_protect":
            # dine-in backlog protection: clear dine-in first while its
            # waiting queue has built up to s_count, else FCFS
            if len(q["dine"]) >= s_count:
                return "dine"
            return fcfs_pick()
        # window-capped priority (c in CAPPED_POLICIES)
        m = S_WINDOW - (n_prior + n_nonprior)
        q_p, q_n = q[c], q["dine" if c == "app" else "app"]
        a_p = max(k_prior - n_prior, 0) if q_n else m
        a_n = max(k_nonprior - n_nonprior, 0) if q_p else m
        w_p = THETA_PRIOR if (q_p and a_p > 0) else 0.0
        w_n = THETA_NONPRIOR if (q_n and a_n > 0) else 0.0
        if w_p > w_n:
            return c
        if w_n > w_p:
            return "dine" if c == "app" else "app"
        assert not q_p and not q_n, "kitchen stalled with orders waiting"
        return None

    def start_service(t):
        # NB: all plain-name assignments here MUST be declared nonlocal —
        # pre-2026-11-30 they silently wrote local variables, so `les` was
        # identically 0, `last_start_flag` never fired, and `since_last_event`
        # missed B events in every historical dataset (the "LES modeling"
        # known issue; see git history for the ablation trail).
        nonlocal in_svc, app_svc_start, last_start_wait, last_kind, last_app_event_t
        ch = pick(t)
        if ch is None:
            return
        a0, oid = q[ch].popleft()
        svc = float(rng.exponential(MU))
        in_svc = (t + svc, ch, a0, t, oid)
        served[ch] += 1
        if ch == "app":
            ev["B"].append(t); last_app_event_t = t; last_kind = "B"
            last_start_wait = t - a0
            app_svc_start = t

    while True:
        labeling_done = len(feat_rows) >= n_app_labels
        system_empty = not in_svc and not q["app"] and not q["dine"]
        if labeling_done and system_empty:
            break
        if not labeling_done and arrival_count >= max_orders and system_empty:
            raise RuntimeError("label target unreachable within max_orders")

        if not labeling_done and arrival_count < max_orders:
            if pos["app"] >= len(arr["app"]):
                ensure("app")
            if pos["dine"] >= len(arr["dine"]):
                ensure("dine")
            ch, t_arr = next_arrival()
        else:
            ch, t_arr = None, np.inf
        t_ready = in_svc[0] if in_svc else np.inf

        if t_arr <= t_ready:
            pos[ch] += 1; arrival_count += 1
            oid = arrival_count
            if ch == "app" and c == "thresh" and len(q["app"]) >= s_count:
                # admission control: platform pauses app orders while the
                # waiting queue is at capacity — the arrival generates no
                # order, no visible event, and no label
                n_rejected_app += 1
                continue
            if ch == "app":
                if last_app_arr is not None:
                    gaps.append(t_arr - last_app_arr)
                last_app_arr = t_arr
                if arrival_count > n_warmup and len(feat_rows) < n_app_labels:
                    feat_rows.append(snapshot(t_arr))
                    pending[oid] = len(labels)
                    labels.append(np.nan)
                ev["A"].append(t_arr); last_app_event_t = t_arr; last_kind = "A"
                prune_ev(t_arr)
            q[ch].append((t_arr, oid))
            if in_svc is None:
                start_service(t_arr)
        else:
            t = t_ready
            _, ch, a0, _st, oid = in_svc
            in_svc = None
            if c in CAPPED_POLICIES:
                if ch == c:
                    n_prior += 1
                else:
                    n_nonprior += 1
                if n_prior + n_nonprior == S_WINDOW:
                    n_prior = n_nonprior = 0
            T = t - a0
            if oid > n_warmup:
                stats[ch].append(T)
            if ch == "app" and oid > n_warmup:
                svc_sum += t - _st; svc_n += 1
            if ch == "app":
                ev["C"].append(t); last_app_event_t = t; last_kind = "C"
                last_ready_T = T
                app_svc_start = None
                if oid in pending:
                    labels[pending[oid]] = T
                ready_T.append(T); ready_sum += T
                prune_ev(t)
            start_service(t)

    if len(labels) != n_app_labels or np.isnan(labels).any():
        raise RuntimeError(f"labels incomplete: {sum(np.isnan(labels))} missing")

    def sm(x):
        x = np.asarray(x)
        return dict(n=int(x.size), mean=float(x.mean()) if x.size else None,
                    p95=float(np.percentile(x, 95)) if x.size else None)
    stats = {ch: sm(stats[ch]) for ch in ("app", "dine")}
    stats["theory_mean"] = 1.0 / (MU - rho)   # M/M/1 sojourn, work-conserving check
    stats["mu_hat"] = (svc_sum / svc_n) if svc_n else None
    stats["svc_n"] = svc_n
    stats["n_rejected_app"] = n_rejected_app
    return np.asarray(feat_rows), np.asarray(labels), stats
