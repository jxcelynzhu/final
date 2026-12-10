import numpy as np
from scipy.special import erfc


def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    x = np.asarray(x, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    S0 = np.asarray(S0, dtype=float)
    S1 = np.asarray(S1, dtype=float)

    _, logdet0 = np.linalg.slogdet(S0)
    _, logdet1 = np.linalg.slogdet(S1)

    d = x.shape[-1]
    z0 = (x - mu0).reshape(-1, d)
    z1 = (x - mu1).reshape(-1, d)

    q0 = np.einsum("ni,ij,nj->n", z0, np.linalg.inv(S0), z0)
    q1 = np.einsum("ni,ij,nj->n", z1, np.linalg.inv(S1), z1)

    return (0.5 * (q0 - q1 + logdet0 - logdet1)).reshape(x.shape[:-1])


def linear_discriminant(x, mu0, mu1, S):
    x = np.asarray(x, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    S = np.asarray(S, dtype=float)

    w = np.linalg.solve(S, mu1 - mu0)
    tau = 0.5 * (w @ (mu1 + mu0))
    return x @ w - tau


def q_function(x):
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def empirical_error_rate(decisions, truth):
    decisions = np.asarray(decisions)
    truth = np.asarray(truth)
    return float(np.mean(decisions != truth))


def roc_curve_from_scores(s0, s1):
    s0 = np.asarray(s0, dtype=float)
    s1 = np.asarray(s1, dtype=float)
    n0, n1 = len(s0), len(s1)

    scores = np.concatenate([s0, s1])
    labels = np.concatenate([np.zeros(n0, dtype=np.int8), np.ones(n1, dtype=np.int8)])

    order = np.argsort(scores)[::-1]
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    tp = np.cumsum(labels_sorted)
    fp = np.cumsum(1 - labels_sorted)

    distinct_idx = np.where(np.diff(scores_sorted) != 0)[0]
    threshold_idx = np.append(distinct_idx, len(scores_sorted) - 1)

    pfa = np.concatenate([[0.0], fp[threshold_idx] / n0])
    pd = np.concatenate([[0.0], tp[threshold_idx] / n1])

    auc = float(np.trapz(pd, pfa))
    return pfa, pd, auc


def simulate_screening_mc(mu_h, sigma_h, mu_d, sigma_d, thresholds, n_trials, rng):
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype=float))

    healthy_samples = rng.normal(mu_h, sigma_h, size=n_trials)
    diseased_samples = rng.normal(mu_d, sigma_d, size=n_trials)

    results = []
    for t in thresholds:
        pfa_ana = float(0.5 * erfc((t - mu_h) / (sigma_h * np.sqrt(2.0))))
        pd_ana = float(0.5 * erfc((t - mu_d) / (sigma_d * np.sqrt(2.0))))

        pfa_emp = float(np.mean(healthy_samples > t))
        pd_emp = float(np.mean(diseased_samples > t))

        se_pfa = float(np.sqrt(pfa_emp * (1.0 - pfa_emp) / n_trials))
        se_pd = float(np.sqrt(pd_emp * (1.0 - pd_emp) / n_trials))

        results.append({
            "threshold": float(t),
            "pfa_analytic": pfa_ana,
            "pfa_empirical": pfa_emp,
            "pfa_se": se_pfa,
            "pd_analytic": pd_ana,
            "pd_empirical": pd_emp,
            "pd_se": se_pd,
            "n_trials": int(n_trials),
        })

    return results


def random_linear_rules_roc(mu0, mu1, Sigma, n_rules, rng):

  mu0 = np.asarray(mu0, dtype=float)
  mu1 = np.asarray(mu1, dtype=float)
  Sigma = np.asarray(Sigma, dtype=float)

  angles = rng.uniform(0.0, 2.0 * np.pi, size=n_rules)
  A = np.column_stack([np.cos(angles), np.sin(angles)])

  mean0 = A @ mu0
  mean1 = A @ mu1
  var = np.sum((A @ Sigma) * A, axis=1)
  std = np.sqrt(var)

  mid = 0.5 * (mean0 + mean1)
  c = rng.uniform(mid - 4.0 * std, mid + 4.0 * std)

  pfa_rules = 0.5 * erfc((c - mean0) / (std * np.sqrt(2.0)))
  pd_rules = 0.5 * erfc((c - mean1) / (std * np.sqrt(2.0)))

  return pfa_rules, pd_rules, angles