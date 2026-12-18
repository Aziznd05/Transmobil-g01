from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from transmobil.conformal.aci import AdaptiveConformalCQR


def main() -> None:
    rng = np.random.default_rng(42)

    # 1) Calibration initiale (mois 8 simulé)
    n_cal = 1000
    scores_cal = np.abs(rng.normal(0.0, 5.0, size=n_cal))

    # 2) Flux de validation / feedback (mois 9 simulé avec shift au milieu)
    n_stream = 1500
    noise = rng.normal(0.0, 5.0, size=n_stream)
    shift_at = n_stream // 2
    noise[shift_at:] = rng.normal(0.0, 12.0, size=n_stream - shift_at)
    y_true = 30.0 + noise

    # Modèle brut simulé : quantiles constants autour de 30
    lo_raw = np.full(n_stream, 25.0)
    hi_raw = np.full(n_stream, 35.0)

    alpha = 0.1
    aci = AdaptiveConformalCQR(alpha_target=alpha, gamma=0.02).fit(scores_cal)

    out_path = Path("logs/aci_replay.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    covered_hist: list[int] = []
    window = 200
    rows = []

    for t in range(n_stream):
        lo_i = lo_raw[t : t + 1]
        hi_i = hi_raw[t : t + 1]

        lower, upper = aci.predict_interval(lo_i, hi_i)
        cov = int(lower[0] <= y_true[t] <= upper[0])
        covered_hist.append(cov)

        rolling_cov = float(np.mean(covered_hist[-window:]))

        rows.append(
            {
                "t": t,
                "y_true": float(y_true[t]),
                "lower": float(lower[0]),
                "upper": float(upper[0]),
                "covered": cov,
                "alpha_t": aci.alpha_t_,
                "qhat": aci.qhat_,
                "rolling_cov_200": rolling_cov,
            }
        )

        # Simule l'appel POST /feedback
        aci.update(
            y_true=y_true[t : t + 1],
            lower=lower,
            upper=upper,
            lo_raw=lo_i,
            hi_raw=hi_i,
        )

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    pre = np.mean([r["covered"] for r in rows[:shift_at]])
    post = np.mean([r["covered"] for r in rows[-400:]])
    print(f"Replay terminé -> {out_path}")
    print(f"Couverture avant shift : {pre:.2%}")
    print(f"Couverture post-shift  : {post:.2%}")
    print(f"alpha_t final          : {aci.alpha_t_:.4f}")
    print(f"qhat final             : {aci.qhat_:.3f}")


if __name__ == "__main__":
    main()