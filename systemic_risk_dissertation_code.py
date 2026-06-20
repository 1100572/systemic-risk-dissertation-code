import numpy as np
import matplotlib.pyplot as plt


n = 6
L = np.array([
    [0, 60, 40, 0, 0, 0],
    [0, 0, 50, 50, 0, 0],
    [0, 0, 0, 60, 40, 0],
    [30, 0, 0, 0, 50, 50],
    [40, 30, 0, 0, 0, 50],
    [50, 40, 0, 0, 0, 0]
], dtype=float)
e = np.array([5, 5, 5, 5, 5, 5], dtype=float)

def compute_Pi(L):
    L_total = L.sum(axis=1)
    Pi = np.zeros_like(L)

    for i in range(len(L)):
        if L_total[i] > 0:
            Pi[i] = L[i] / L_total[i]

    return L_total, Pi

def clearing_EN(e, L_total, Pi, tol=1e-6, max_iter=1000):
    p = np.copy(L_total)

    for _ in range(max_iter):
        incoming_payments = Pi.T @ p
        p_new = np.minimum(L_total, e + incoming_payments)

        if np.linalg.norm(p_new - p) < tol:
            return p_new

        p = p_new

    return p

L_total, Pi = compute_Pi(L)
p_EN = clearing_EN(e, L_total, Pi)

default_status = p_EN < L_total


companies = np.arange(1, n + 1)
x = np.arange(n)
plt.figure()
plt.bar(x - 0.2, L_total, width=0.4, label='Nominal Liabilities')
plt.bar(x + 0.2, p_EN, width=0.4, label='Actual Payments')
plt.xticks(x, companies)
plt.xlabel('Company')
plt.ylabel('Amount')
plt.title('Nominal Liabilities vs Clearing Payments under EN Model')
plt.legend()
plt.show()


print("Liability matrix L:")
print(L)
print("\nExternal assets e:")
print(e)
print("\nNominal liabilities:")
print(L_total)
print("\nClearing payments:")
print(p_EN)
print("\nDefault status:")
for i in range(n):
    print(f"Company {i+1}: {'Default' if default_status[i] else 'No default'}")

print("\nNumber of defaults:", default_status.sum())
print("\nTotal nominal liabilities:", L_total.sum())
print("Total actual payments:", p_EN.sum())
print("Total shortfall:", L_total.sum() - p_EN.sum())


e_base = np.array([5, 5, 5, 5, 5, 5], dtype=float)
e_scales = np.linspace(0.5, 8.0, 16)
total_payments_e = []
total_shortfalls_e = []
num_defaults_e = []

for scale in e_scales:
    e_new = scale * e_base
    p_new = clearing_EN(e_new, L_total, Pi)
    total_payment = p_new.sum()
    total_shortfall = L_total.sum() - total_payment
    num_defaults = np.sum(p_new < L_total)
    total_payments_e.append(total_payment)
    total_shortfalls_e.append(total_shortfall)
    num_defaults_e.append(num_defaults)


plt.figure()
plt.plot(e_scales, total_payments_e, marker='o')
plt.xlabel('External Asset Scale')
plt.ylabel('Total Clearing Payment')
plt.title('Effect of External Assets on Total Clearing Payments')
plt.show()


plt.figure()
plt.plot(e_scales, total_shortfalls_e, marker='o')
plt.xlabel('External Asset Scale')
plt.ylabel('Total Shortfall')
plt.title('Effect of External Assets on Total Shortfall')
plt.show()


plt.figure()
plt.plot(e_scales, num_defaults_e, marker='o')
plt.xlabel('External Asset Scale')
plt.ylabel('Number of Defaults')
plt.title('Effect of External Assets on Number of Defaults')
plt.show()


print("Effect of external assets:")
print("Scale | Total Payment | Total Shortfall | Number of Defaults")
for scale, payment, shortfall, defaults in zip(
    e_scales, total_payments_e, total_shortfalls_e, num_defaults_e
):
    print(f"{scale:.2f} | {payment:.2f} | {shortfall:.2f} | {defaults}")

import numpy as np
import matplotlib.pyplot as plt

n = 6
L_total_fixed = np.array([100, 100, 100, 100, 100, 100], dtype=float)
e_fixed = np.array([5, 5, 5, 5, 5, 5], dtype=float)

def compute_Pi(L):
    L_total = L.sum(axis=1)
    Pi = np.zeros_like(L)

    for i in range(len(L)):
        if L_total[i] > 0:
            Pi[i] = L[i] / L_total[i]

    return L_total, Pi

def clearing_EN(e, L_total, Pi, tol=1e-6, max_iter=1000):
    p = np.copy(L_total)

    for _ in range(max_iter):
        incoming_payments = Pi.T @ p
        p_new = np.minimum(L_total, e + incoming_payments)

        if np.linalg.norm(p_new - p) < tol:
            return p_new

        p = p_new

    return p


L_concentrated = np.array([
    [0, 100, 0, 0, 0, 0],
    [0, 0, 100, 0, 0, 0],
    [0, 0, 0, 100, 0, 0],
    [0, 0, 0, 0, 100, 0],
    [0, 0, 0, 0, 0, 100],
    [100, 0, 0, 0, 0, 0]
], dtype=float)


L_diversified = np.array([
    [0, 25, 25, 25, 25, 0],
    [0, 0, 25, 25, 25, 25],
    [25, 0, 0, 25, 25, 25],
    [25, 25, 0, 0, 25, 25],
    [25, 25, 25, 0, 0, 25],
    [25, 25, 25, 25, 0, 0]
], dtype=float)


L_core_exposed = np.array([
    [0, 60, 30, 10, 0, 0],
    [0, 0, 60, 30, 10, 0],
    [0, 0, 0, 60, 30, 10],
    [60, 0, 0, 0, 30, 10],
    [60, 30, 0, 0, 0, 10],
    [60, 30, 10, 0, 0, 0]
], dtype=float)

L_scenarios = {
    "Concentrated": L_concentrated,
    "Diversified": L_diversified,
    "Core-exposed": L_core_exposed
}

scenario_names = []
total_payments = []
total_shortfalls = []
num_defaults = []
clearing_vectors = []

for name, L_current in L_scenarios.items():
    L_total, Pi = compute_Pi(L_current)
    p = clearing_EN(e_fixed, L_total, Pi)

    scenario_names.append(name)
    total_payments.append(p.sum())
    total_shortfalls.append(L_total.sum() - p.sum())
    num_defaults.append(np.sum(p < L_total))
    clearing_vectors.append(p)

    print("\nScenario:", name)
    print("Total liabilities:", L_total)
    print("Clearing vector:", p)
    print("Number of defaults:", np.sum(p < L_total))
    print("Total payment:", p.sum())
    print("Total shortfall:", L_total.sum() - p.sum())


plt.figure()
plt.plot(scenario_names, total_payments, marker='o')
plt.xlabel('Liability Structure')
plt.ylabel('Total Clearing Payment')
plt.title('Effect of Liability Structure on Total Payments')
plt.show()


plt.figure()
plt.plot(scenario_names, num_defaults, marker='o')
plt.xlabel('Liability Structure')
plt.ylabel('Number of Defaults')
plt.title('Effect of Liability Structure on Defaults')
plt.show()


x = np.arange(n)
width = 0.25

plt.figure()
plt.bar(x - width, clearing_vectors[0], width=width, label='Concentrated')
plt.bar(x, clearing_vectors[1], width=width, label='Diversified')
plt.bar(x + width, clearing_vectors[2], width=width, label='Core-exposed')
plt.xlabel('Company')
plt.ylabel('Clearing Payment')
plt.title('Clearing Vectors under Different Liability Structures')
plt.legend()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

n = 6
L = np.array([
    [0, 60, 40, 0, 0, 0],
    [0, 0, 50, 50, 0, 0],
    [0, 0, 0, 60, 40, 0],
    [30, 0, 0, 0, 50, 50],
    [40, 30, 0, 0, 0, 50],
    [50, 40, 0, 0, 0, 0]
], dtype=float)

e = np.array([5, 5, 5, 5, 5, 5], dtype=float)
def compute_Pi(L):
    L_total = L.sum(axis=1)
    Pi = np.zeros_like(L)

    for i in range(len(L)):
        if L_total[i] > 0:
            Pi[i] = L[i] / L_total[i]

    return L_total, Pi


def clearing_EN(e, L_total, Pi, tol=1e-6, max_iter=1000):
    p = np.copy(L_total)

    for _ in range(max_iter):
        incoming_payments = Pi.T @ p
        p_new = np.minimum(L_total, e + incoming_payments)

        if np.linalg.norm(p_new - p) < tol:
            return p_new

        p = p_new

    return p


def clearing_RV(e, L_total, Pi, alpha, beta, tol=1e-6, max_iter=1000):
    p = np.copy(L_total)

    for _ in range(max_iter):
        incoming_payments = Pi.T @ p
        available_resources = e + incoming_payments
        recovery_resources = alpha * e + beta * incoming_payments
        solvent = L_total <= available_resources
        p_new = np.where(solvent, L_total, recovery_resources)
        p_new = np.minimum(L_total, p_new)

        if np.linalg.norm(p_new - p) < tol:
            return p_new

        p = p_new

    return p

L_total, Pi = compute_Pi(L)
p_EN = clearing_EN(e, L_total, Pi)
alpha_base = 0.8
beta_base = 0.8
p_RV = clearing_RV(e, L_total, Pi, alpha=alpha_base, beta=beta_base)


companies = np.arange(1, n + 1)
x = np.arange(n)
width = 0.25

plt.figure()
plt.bar(x - width, L_total, width=width, label='Nominal Liabilities')
plt.bar(x, p_EN, width=width, label='EN Payments')
plt.bar(x + width, p_RV, width=width, label='RV Payments')

plt.xticks(x, companies)
plt.xlabel('Company')
plt.ylabel('Amount')
plt.title('Nominal Liabilities, EN Payments and RV Payments')
plt.legend()
plt.savefig("6.png", dpi=300, bbox_inches='tight')
plt.show()

print("Baseline results")
print("Alpha:", alpha_base)
print("Beta:", beta_base)
print("Nominal liabilities:", L_total)
print("EN payments:", p_EN)
print("RV payments:", p_RV)
print("EN total payment:", p_EN.sum())
print("RV total payment:", p_RV.sum())
print("RV number of defaults:", np.sum(p_RV < L_total))


recovery_values = np.linspace(0.4, 1.0, 13)


beta_fixed = 0.8

total_payments_alpha = []
num_defaults_alpha = []

for alpha in recovery_values:
    p_tmp = clearing_RV(e, L_total, Pi, alpha=alpha, beta=beta_fixed)
    total_payments_alpha.append(p_tmp.sum())
    num_defaults_alpha.append(np.sum(p_tmp < L_total))


alpha_fixed = 0.8

total_payments_beta = []
num_defaults_beta = []

for beta in recovery_values:
    p_tmp = clearing_RV(e, L_total, Pi, alpha=alpha_fixed, beta=beta)
    total_payments_beta.append(p_tmp.sum())
    num_defaults_beta.append(np.sum(p_tmp < L_total))


total_payments_both = []
num_defaults_both = []

for r in recovery_values:
    p_tmp = clearing_RV(e, L_total, Pi, alpha=r, beta=r)
    total_payments_both.append(p_tmp.sum())
    num_defaults_both.append(np.sum(p_tmp < L_total))


plt.figure()
plt.plot(recovery_values, total_payments_alpha, marker='o', label='Vary alpha, beta=0.8')
plt.plot(recovery_values, total_payments_beta, marker='o', label='Vary beta, alpha=0.8')
plt.plot(recovery_values, total_payments_both, marker='o', label='Vary alpha=beta')

plt.xlabel('Recovery Rate')
plt.ylabel('Total Clearing Payment')
plt.title('Effect of Recovery Rates on Total Clearing Payments')
plt.legend()
plt.savefig("7.png", dpi=300, bbox_inches='tight')
plt.show()


plt.figure()
plt.plot(recovery_values, num_defaults_alpha, marker='o', label='Vary alpha, beta=0.8')
plt.plot(recovery_values, num_defaults_beta, marker='o', label='Vary beta, alpha=0.8')
plt.plot(recovery_values, num_defaults_both, marker='o', label='Vary alpha=beta')

plt.xlabel('Recovery Rate')
plt.ylabel('Number of Defaults')
plt.title('Effect of Recovery Rates on Number of Defaults')
plt.legend()
plt.savefig("8.png", dpi=300, bbox_inches='tight')
plt.show()


alpha_values = np.linspace(0.4, 1.0, 13)
beta_values = np.linspace(0.4, 1.0, 13)

payment_grid = np.zeros((len(alpha_values), len(beta_values)))

for i, alpha in enumerate(alpha_values):
    for j, beta in enumerate(beta_values):
        p_tmp = clearing_RV(e, L_total, Pi, alpha=alpha, beta=beta)
        payment_grid[i, j] = p_tmp.sum()

plt.figure()
plt.imshow(
    payment_grid,
    origin='lower',
    extent=[beta_values[0], beta_values[-1], alpha_values[0], alpha_values[-1]],
    aspect='auto'
)
plt.colorbar(label='Total Clearing Payment')
plt.xlabel('Beta: Recovery Rate on Interbank Assets')
plt.ylabel('Alpha: Recovery Rate on External Assets')
plt.title('Total Clearing Payments under Different Alpha and Beta')
plt.savefig("9.png", dpi=300, bbox_inches='tight')
plt.show()


import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from IPython.display import display

np.random.seed(7)


def generate_toy_data(T=252):
    dates = pd.bdate_range("2024-01-01", periods=T)


    market = np.random.normal(0, 0.01, T)


    stress_idx = np.random.choice(T, size=22, replace=False)
    market[stress_idx] += np.random.normal(-0.035, 0.018, size=22)


    firms = {
        "A": {"beta": 1.9, "sigma": 0.030, "W": 10, "D": 150},
        "B": {"beta": 0.7, "sigma": 0.012, "W": 20, "D": 250},
        "C": {"beta": 1.3, "sigma": 0.020, "W": 15, "D": 170},
        "D": {"beta": 0.6, "sigma": 0.010, "W": 40, "D": 500},
        "E": {"beta": 1.1, "sigma": 0.016, "W": 25, "D": 300},
    }

    df = pd.DataFrame({"date": dates, "market_return": market})

    for name, p in firms.items():
        eps = np.random.normal(0, p["sigma"], T)
        df[name] = 0.0002 + p["beta"] * market + eps


    df["system_return"] = df["market_return"] + np.random.normal(0, 0.004, T)

    return df, firms


def compute_covar(df, firm, q=0.05):
    y = df["system_return"]
    X = sm.add_constant(df[firm])

    model = sm.QuantReg(y, X).fit(q=q)

    var_i = df[firm].quantile(q)
    med_i = df[firm].median()

    covar_distress = model.params["const"] + model.params[firm] * var_i
    covar_median = model.params["const"] + model.params[firm] * med_i
    delta_covar = covar_distress - covar_median

    return {
        "firm": firm,
        "VaR_i": var_i,
        "CoVaR": covar_distress,
        "CoVaR_median": covar_median,
        "DeltaCoVaR": delta_covar,
        "qreg_beta": model.params[firm],
    }


def compute_srisk(df, firms, q=0.05, k=0.08):
    crash_threshold = df["market_return"].quantile(q)
    crash_days = df["market_return"] <= crash_threshold

    rows = []
    for firm, p in firms.items():

        lrmes = max(0.0, -df.loc[crash_days, firm].mean())


        srisk_raw = k * p["D"] - (1 - k) * p["W"] * (1 - lrmes)
        srisk = max(0.0, srisk_raw)

        rows.append({
            "firm": firm,
            "beta": p["beta"],
            "sigma": p["sigma"],
            "W": p["W"],
            "D": p["D"],
            "LRMES": lrmes,
            "SRISK": srisk
        })

    return pd.DataFrame(rows)


df, firms = generate_toy_data()

covar_results = pd.DataFrame([compute_covar(df, f) for f in firms.keys()])
srisk_results = compute_srisk(df, firms)

results = covar_results.merge(srisk_results, on="firm")


results["CoVaR_rank"] = results["CoVaR"].rank(ascending=True, method="min")
results["DeltaCoVaR_rank"] = results["DeltaCoVaR"].rank(ascending=True, method="min")


results["SRISK_rank"] = results["SRISK"].rank(ascending=False, method="min")


results = results.sort_values("CoVaR_rank").reset_index(drop=True)


x = np.arange(len(results["firm"]))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width/2, results["CoVaR"], width, label="CoVaR")
ax.bar(x + width/2, results["DeltaCoVaR"], width, label="Delta CoVaR")

ax.set_xticks(x)
ax.set_xticklabels(results["firm"])
ax.set_title("CoVaR and Delta CoVaR by Institution")
ax.set_ylabel("Value")
ax.legend()
plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(results["firm"], results["SRISK"])
ax.set_title("SRISK by Institution")
ax.set_ylabel("SRISK")
plt.tight_layout()
plt.show()


ranking_table = results[[
    "firm",
    "CoVaR",
    "DeltaCoVaR",
    "CoVaR_rank",
    "SRISK",
    "SRISK_rank"
]].copy()


ranking_table["CoVaR"] = ranking_table["CoVaR"].round(5)
ranking_table["DeltaCoVaR"] = ranking_table["DeltaCoVaR"].round(5)
ranking_table["SRISK"] = ranking_table["SRISK"].round(5)

display(ranking_table)


print("Toy data preview:")
print(df.head(5).to_string(index=False))

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("monte_carlo_20firms_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
N_FIRMS = 20
N_DAYS = 300
N_SIMS = 2000
PROPORTIONS = np.array([0.10, 0.30, 0.50, 0.70, 0.90])
FIRMS = np.array([f"B{i:02d}" for i in range(1, N_FIRMS + 1)])

print("Number of firms:", N_FIRMS)
print("Number of simulations per proportion:", N_SIMS)
print("Proportions:", PROPORTIONS)

def rank_min(values, ascending=True):
    x = np.asarray(values, dtype=float)
    order = np.argsort(x if ascending else -x)
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]

    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and math.isclose(sorted_x[j], sorted_x[i], rel_tol=1e-12, abs_tol=1e-12):
            j += 1
        ranks[order[i:j]] = i + 1
        i = j
    return ranks


def spearman_from_ranks(rank_a, rank_b):
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def top_k_overlap(rank_a, rank_b, k=5):
    top_a = set(np.where(rank_a <= k)[0])
    top_b = set(np.where(rank_b <= k)[0])
    return len(top_a & top_b) / k

def generate_characteristics(rng):
    size_factor = rng.lognormal(mean=0.0, sigma=0.55, size=N_FIRMS)
    size_factor = size_factor / size_factor.mean()

    debt = 180.0 * size_factor * rng.uniform(0.85, 1.25, size=N_FIRMS)
    equity = debt * rng.uniform(0.055, 0.16, size=N_FIRMS)

    beta = 0.55 + 1.25 * (size_factor - size_factor.min()) / (size_factor.max() - size_factor.min() + 1e-12)
    beta += rng.normal(0.0, 0.18, size=N_FIRMS)
    beta = np.clip(beta, 0.35, 2.2)

    sigma = rng.uniform(0.010, 0.030, size=N_FIRMS)

    return pd.DataFrame(
        {
            "firm": FIRMS,
            "size_factor": size_factor,
            "D": debt,
            "W": equity,
            "beta": beta,
            "sigma": sigma,
        }
    )

def simulate_returns(chars, rng):
    market = rng.normal(0.0001, 0.010, N_DAYS)

    stress_idx = rng.choice(N_DAYS, size=max(20, N_DAYS // 12), replace=False)
    market[stress_idx] += rng.normal(-0.035, 0.016, size=len(stress_idx))

    system_return = market + rng.normal(0.0, 0.004, N_DAYS)

    data = {"market_return": market, "system_return": system_return}
    for _, row in chars.iterrows():
        eps = rng.normal(0.0, row["sigma"], N_DAYS)
        data[row["firm"]] = 0.0002 + row["beta"] * market + eps

    return pd.DataFrame(data)

def generate_counterparty_weights(chars, rng):
    n = len(chars)
    weights_matrix = np.zeros((n, n), dtype=float)
    attractiveness = chars["size_factor"].to_numpy(dtype=float) ** 0.8

    for i in range(n):
        weights = attractiveness * rng.lognormal(mean=0.0, sigma=0.35, size=n)
        weights[i] = 0.0
        weights_matrix[i] = weights / weights.sum()

    return weights_matrix


def generate_external_assets(chars, weights_matrix, reference_proportion):
    pbar = chars["D"].to_numpy(dtype=float)
    reference_liabilities = reference_proportion * pbar[:, None] * weights_matrix
    reference_pi = reference_liabilities / pbar[:, None]
    incoming_at_reference = reference_pi.T @ pbar

    buffer = np.linspace(0.02, 0.05, len(pbar)) * pbar
    return np.maximum(0.04 * pbar, pbar - incoming_at_reference + buffer)


def generate_liability_matrix(chars, interbank_proportion, weights_matrix, external_assets):
    pbar = chars["D"].to_numpy(dtype=float)
    liabilities = interbank_proportion * pbar[:, None] * weights_matrix
    pi = liabilities / pbar[:, None]
    return pbar, pi, external_assets.copy(), liabilities

def clearing_en(e, pbar, pi, tol=1e-10, max_iter=2000):
    p = pbar.copy()
    for _ in range(max_iter):
        p_new = np.maximum(0.0, np.minimum(pbar, e + pi.T @ p))
        if np.linalg.norm(p_new - p, ord=1) < tol:
            return p_new
        p = p_new
    return p


def network_scores_en(pbar, pi, e):
    baseline = clearing_en(e, pbar, pi)
    scores = np.zeros(len(pbar), dtype=float)
    cascade_defaults = np.zeros(len(pbar), dtype=float)

    for i in range(len(pbar)):
        for scale in [0.45, 0.65, 0.85, 1.05, 1.25]:
            e_shocked = e.copy()
            e_shocked[i] = max(0.0, e[i] - scale * (e[i] + 0.20 * pbar[i]))
            shocked = clearing_en(e_shocked, pbar, pi)
            score = baseline.sum() - shocked.sum()
            if score > 1e-8 or scale == 1.25:
                scores[i] = max(0.0, score)
                cascade_defaults[i] = np.sum(shocked < pbar - 1e-7)
                break

    if np.ptp(scores) < 1e-8:
        for i in range(len(pbar)):
            e_shocked = e.copy()
            e_shocked[i] = -1.0 * pbar[i]
            shocked = clearing_en(e_shocked, pbar, pi)
            scores[i] = baseline.sum() - shocked.sum()
            cascade_defaults[i] = np.sum(shocked < pbar - 1e-7)

    return scores, cascade_defaults

def compute_market_scores(df, chars, q=0.05, k=0.08):
    rows = []
    crash_threshold = df["market_return"].quantile(q)
    crash_days = df["market_return"] <= crash_threshold

    y = df["system_return"].to_numpy(dtype=float)

    for _, row in chars.iterrows():
        firm = row["firm"]
        x = df[firm].to_numpy(dtype=float)

        X = np.column_stack([np.ones(len(x)), x])
        const, slope = np.linalg.lstsq(X, y, rcond=None)[0]

        var_i = np.quantile(x, q)
        covar = const + slope * var_i

        lrmes = max(0.0, -float(df.loc[crash_days, firm].mean()))
        srisk = k * row["D"] - (1.0 - k) * row["W"] * (1.0 - lrmes)

        rows.append(
            {
                "firm": firm,
                "CoVaR": covar,
                "SRISK": srisk,
                "LRMES": lrmes,
            }
        )

    return pd.DataFrame(rows)

def run_simulation():
    summary_rows = []
    firm_rows = []
    exposure_rows = []

    for proportion in PROPORTIONS:
        for sim in range(1, N_SIMS + 1):
            rng = np.random.default_rng(SEED + sim)
            chars = generate_characteristics(rng)
            weights_matrix = generate_counterparty_weights(chars, rng)
            external_assets = generate_external_assets(chars, weights_matrix, float(PROPORTIONS[0]))
            returns = simulate_returns(chars, rng)
            market = compute_market_scores(returns, chars)

            covar_rank = rank_min(market["CoVaR"].to_numpy(), ascending=True)
            srisk_rank = rank_min(market["SRISK"].to_numpy(), ascending=False)

            pbar, pi, e, liabilities = generate_liability_matrix(chars, float(proportion), weights_matrix, external_assets)
            net_score, default_count = network_scores_en(pbar, pi, e)
            network_rank = rank_min(net_score, ascending=False)

            interbank_assets = liabilities.sum(axis=0)
            equity = chars["W"].to_numpy(dtype=float)

            exposure_rows.append(
                {
                    "simulation": sim,
                    "interbank_liability_proportion": proportion,
                    "system_interbank_assets_to_equity": interbank_assets.sum() / equity.sum(),
                    "average_firm_interbank_assets_to_equity": np.mean(interbank_assets / equity),
                    "realised_interbank_liability_share": liabilities.sum() / pbar.sum(),
                }
            )

            for comparison, market_rank in [
                ("Network vs CoVaR", covar_rank),
                ("Network vs SRISK", srisk_rank),
            ]:
                summary_rows.append(
                    {
                        "simulation": sim,
                        "interbank_liability_proportion": proportion,
                        "comparison": comparison,
                        "spearman": spearman_from_ranks(network_rank, market_rank),
                        "top5_overlap": top_k_overlap(network_rank, market_rank, k=5),
                    }
                )

            for idx, firm in enumerate(FIRMS):
                firm_rows.append(
                    {
                        "simulation": sim,
                        "interbank_liability_proportion": proportion,
                        "firm": firm,
                        "total_liabilities": pbar[idx],
                        "interbank_liabilities": liabilities[idx].sum(),
                        "interbank_assets": interbank_assets[idx],
                        "equity": equity[idx],
                        "interbank_assets_to_equity": interbank_assets[idx] / equity[idx],
                        "network_score": net_score[idx],
                        "default_count_after_shock": default_count[idx],
                        "network_rank": network_rank[idx],
                        "CoVaR": market.loc[idx, "CoVaR"],
                        "SRISK": market.loc[idx, "SRISK"],
                        "CoVaR_rank": covar_rank[idx],
                        "SRISK_rank": srisk_rank[idx],
                    }
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(firm_rows), pd.DataFrame(exposure_rows)


summary_df, firm_df, exposure_df = run_simulation()
summary_df.head()

summary_df.to_csv(OUTPUT_DIR / "ranking_comparison_by_simulation.csv", index=False)
firm_df.to_csv(OUTPUT_DIR / "firm_level_scores.csv", index=False)
exposure_df.to_csv(OUTPUT_DIR / "interbank_asset_exposure_by_simulation.csv", index=False)

aggregate = (
    summary_df.groupby(["interbank_liability_proportion", "comparison"])
    .agg(
        mean_spearman=("spearman", "mean"),
        sd_spearman=("spearman", "std"),
        se_spearman=("spearman", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        mean_top5_overlap=("top5_overlap", "mean"),
        sd_top5_overlap=("top5_overlap", "std"),
        se_top5_overlap=("top5_overlap", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    )
    .reset_index()
)

exposure_aggregate = (
    exposure_df.groupby("interbank_liability_proportion")
    .agg(
        mean_system_interbank_assets_to_equity=("system_interbank_assets_to_equity", "mean"),
        sd_system_interbank_assets_to_equity=("system_interbank_assets_to_equity", "std"),
        mean_realised_interbank_liability_share=("realised_interbank_liability_share", "mean"),
    )
    .reset_index()
)

aggregate.to_csv(OUTPUT_DIR / "aggregate_results.csv", index=False)
exposure_aggregate.to_csv(OUTPUT_DIR / "aggregate_interbank_asset_exposure.csv", index=False)

display(aggregate.round(4))
display(exposure_aggregate.round(4))

plt.style.use("default")

def plot_metric(df, metric, se_metric, ylabel, title, filename, ylim=None):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for comparison, sub in df.groupby("comparison"):
        sub = sub.sort_values("interbank_liability_proportion")
        ax.errorbar(
            sub["interbank_liability_proportion"],
            sub[metric],
            yerr=1.96 * sub[se_metric],
            marker="o",
            linewidth=2,
            capsize=4,
            label=comparison,
        )
    ax.set_xlabel("Interbank liability proportion")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.show()


plot_metric(
    aggregate,
    "mean_spearman",
    "se_spearman",
    "Mean Spearman correlation",
    "EN ranking vs market-based rankings with 95% CI",
    "spearman_by_interbank_proportion.png",
    ylim=(-1, 1),
)

plot_metric(
    aggregate,
    "mean_top5_overlap",
    "se_top5_overlap",
    "Mean Top-5 overlap",
    "Top-5 overlap between EN and market-based rankings with 95% CI",
    "top5_overlap_by_interbank_proportion.png",
    ylim=(0, 1),
)

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot(
    exposure_aggregate["interbank_liability_proportion"],
    exposure_aggregate["mean_system_interbank_assets_to_equity"],
    marker="o",
    linewidth=2,
    color="purple",
)
ax.set_xlabel("Interbank liability proportion")
ax.set_ylabel("Interbank assets / equity")
ax.set_title("Implied interbank asset exposure")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "interbank_assets_to_equity_by_proportion.png", bbox_inches="tight")
plt.show()

g = firm_df.groupby(["interbank_liability_proportion", "simulation"])

checks = {
    "number_of_firms": N_FIRMS,
    "number_of_proportions": len(PROPORTIONS),
    "simulations_per_proportion": N_SIMS,
    "all_zero_en_vectors": int(g["network_score"].apply(lambda x: (x.abs() <= 1e-8).all()).sum()),
    "no_variation_en_vectors": int(g["network_score"].apply(lambda x: x.max() - x.min() <= 1e-8).sum()),
    "nan_spearman": int(summary_df["spearman"].isna().sum()),
    "nan_top5_overlap": int(summary_df["top5_overlap"].isna().sum()),
}

share_check = (
    firm_df.groupby(["interbank_liability_proportion", "simulation"])["interbank_liabilities"].sum()
    / firm_df.groupby(["interbank_liability_proportion", "simulation"])["total_liabilities"].sum()
).reset_index(name="realised_share")
share_check["error"] = (share_check["realised_share"] - share_check["interbank_liability_proportion"]).abs()
checks["max_liability_share_error"] = share_check["error"].max()

balance_check = firm_df.groupby(["interbank_liability_proportion", "simulation"])[["interbank_liabilities", "interbank_assets"]].sum()
checks["max_asset_liability_balance_error"] = (balance_check["interbank_liabilities"] - balance_check["interbank_assets"]).abs().max()

checks


selection_targets = aggregate[
    [
        "interbank_liability_proportion",
        "comparison",
        "mean_spearman",
        "sd_spearman",
        "mean_top5_overlap",
        "sd_top5_overlap",
    ]
].copy()

selection_df = summary_df.merge(
    selection_targets,
    on=["interbank_liability_proportion", "comparison"],
    how="left",
)

selection_df["spearman_z"] = (
    (selection_df["spearman"] - selection_df["mean_spearman"])
    / selection_df["sd_spearman"].replace(0, np.nan)
)
selection_df["top5_z"] = (
    (selection_df["top5_overlap"] - selection_df["mean_top5_overlap"])
    / selection_df["sd_top5_overlap"].replace(0, np.nan)
)
selection_df["distance_component"] = selection_df["spearman_z"] ** 2 + selection_df["top5_z"] ** 2

case_distance = (
    selection_df.groupby("simulation", as_index=False)["distance_component"]
    .mean()
    .rename(columns={"distance_component": "distance_from_mc_average"})
    .sort_values("distance_from_mc_average")
)


N_CLOSE_CASES = max(50, int(0.05 * N_SIMS))
close_simulations = set(case_distance.head(N_CLOSE_CASES)["simulation"].astype(int))

stress_pool = firm_df[firm_df["simulation"].astype(int).isin(close_simulations)].copy()
stress_case_row = (
    stress_pool.sort_values(
        ["default_count_after_shock", "network_score", "simulation"],
        ascending=[False, False, True],
    )
    .iloc[0]
)

CASE_SIMULATION = int(stress_case_row["simulation"])
CASE_STRESS_PROPORTION = float(stress_case_row["interbank_liability_proportion"])
CASE_STRESSED_FIRM = stress_case_row["firm"]
CASE_RANK_PROPORTION = 0.70

case_selection_summary = case_distance[case_distance["simulation"] == CASE_SIMULATION].copy()
case_selection_summary["selected_stress_lambda"] = CASE_STRESS_PROPORTION
case_selection_summary["selected_stressed_firm"] = CASE_STRESSED_FIRM
case_selection_summary["default_count_after_shock"] = stress_case_row["default_count_after_shock"]
case_selection_summary["network_score"] = stress_case_row["network_score"]
case_selection_summary.to_csv(OUTPUT_DIR / "appendix_case_selection_summary.csv", index=False)

print("Illustrative simulation:", CASE_SIMULATION)
print("Ranking example lambda:", CASE_RANK_PROPORTION)
print("Stress-propagation lambda:", CASE_STRESS_PROPORTION)
print("Stressed firm for propagation figure:", CASE_STRESSED_FIRM)
display(case_selection_summary.round(4))

def simulate_returns_with_stress_details(chars, rng):
    market_baseline = rng.normal(0.0001, 0.010, N_DAYS)

    stress_idx = rng.choice(N_DAYS, size=max(20, N_DAYS // 12), replace=False)
    stress_shock = rng.normal(-0.035, 0.016, size=len(stress_idx))

    market = market_baseline.copy()
    market[stress_idx] += stress_shock

    system_return = market + rng.normal(0.0, 0.004, N_DAYS)

    data = {"market_return": market, "system_return": system_return}
    for _, row in chars.iterrows():
        eps = rng.normal(0.0, row["sigma"], N_DAYS)
        data[row["firm"]] = 0.0002 + row["beta"] * market + eps

    returns = pd.DataFrame(data)
    stress_details = pd.DataFrame(
        {
            "day": np.arange(N_DAYS),
            "market_baseline": market_baseline,
            "market_return": market,
            "raw_stress_day": False,
            "stress_shock": 0.0,
        }
    )
    stress_details.loc[stress_idx, "raw_stress_day"] = True
    stress_details.loc[stress_idx, "stress_shock"] = stress_shock
    stress_details["srisk_stress_day"] = stress_details["market_return"] <= stress_details["market_return"].quantile(0.05)
    return returns, stress_details


def rebuild_simulation_case(simulation_id, interbank_proportion):
    rng = np.random.default_rng(SEED + int(simulation_id))
    chars = generate_characteristics(rng)
    weights_matrix = generate_counterparty_weights(chars, rng)
    external_assets = generate_external_assets(chars, weights_matrix, float(PROPORTIONS[0]))
    returns, stress_details = simulate_returns_with_stress_details(chars, rng)
    market = compute_market_scores(returns, chars)
    pbar, pi, e, liabilities = generate_liability_matrix(
        chars,
        float(interbank_proportion),
        weights_matrix,
        external_assets,
    )
    net_score, default_count = network_scores_en(pbar, pi, e)

    case_firms = chars.copy()
    case_firms["network_score"] = net_score
    case_firms["default_count_after_shock"] = default_count
    case_firms["CoVaR"] = market["CoVaR"].to_numpy()
    case_firms["SRISK"] = market["SRISK"].to_numpy()
    case_firms["network_rank"] = rank_min(net_score, ascending=False)
    case_firms["CoVaR_rank"] = rank_min(case_firms["CoVaR"].to_numpy(), ascending=True)
    case_firms["SRISK_rank"] = rank_min(case_firms["SRISK"].to_numpy(), ascending=False)
    case_firms["interbank_liabilities"] = liabilities.sum(axis=1)
    case_firms["interbank_assets"] = liabilities.sum(axis=0)
    case_firms["interbank_assets_to_equity"] = case_firms["interbank_assets"] / case_firms["W"]

    return {
        "chars": chars,
        "returns": returns,
        "stress_details": stress_details,
        "market": market,
        "pbar": pbar,
        "pi": pi,
        "e": e,
        "liabilities": liabilities,
        "net_score": net_score,
        "default_count": default_count,
        "case_firms": case_firms,
    }

case_rank = rebuild_simulation_case(CASE_SIMULATION, CASE_RANK_PROPORTION)
case_low = rebuild_simulation_case(CASE_SIMULATION, 0.10)
case_high = rebuild_simulation_case(CASE_SIMULATION, 0.90)
case_stress = rebuild_simulation_case(CASE_SIMULATION, CASE_STRESS_PROPORTION)

case_rank["case_firms"].to_csv(
    OUTPUT_DIR / "appendix_case_firm_scores_lambda_0_70.csv",
    index=False,
)
case_rank["stress_details"].to_csv(
    OUTPUT_DIR / "appendix_case_market_stress_days.csv",
    index=False,
)


stress_details = case_rank["stress_details"].copy()
q05 = stress_details["market_return"].quantile(0.05)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

axes[0].plot(
    stress_details["day"],
    stress_details["market_baseline"],
    color="#9AA0A6",
    linewidth=1.0,
    alpha=0.75,
    label="Baseline market return",
)
axes[0].plot(
    stress_details["day"],
    stress_details["market_return"],
    color="#4C78A8",
    linewidth=1.3,
    label="After stress shocks",
)
raw = stress_details[stress_details["raw_stress_day"]]
axes[0].scatter(
    raw["day"],
    raw["market_return"],
    color="#E45756",
    s=24,
    label="Raw stress days",
    zorder=3,
)
axes[0].axhline(q05, color="#B279A2", linestyle="--", linewidth=1.3, label="5% empirical quantile")
axes[0].set_xlabel("Trading day")
axes[0].set_ylabel("Market return")
axes[0].set_title("Market return with added stress shocks")
axes[0].grid(alpha=0.25)
axes[0].legend(fontsize=8, loc="lower right")

bins = np.linspace(
    min(stress_details["market_baseline"].min(), stress_details["market_return"].min()),
    max(stress_details["market_baseline"].max(), stress_details["market_return"].max()),
    28,
)
axes[1].hist(
    stress_details["market_baseline"],
    bins=bins,
    alpha=0.55,
    color="#9AA0A6",
    label="Baseline",
)
axes[1].hist(
    stress_details["market_return"],
    bins=bins,
    alpha=0.65,
    color="#4C78A8",
    label="After stress shocks",
)
axes[1].axvline(q05, color="#B279A2", linestyle="--", linewidth=1.5, label="5% empirical quantile")
axes[1].set_xlabel("Market return")
axes[1].set_ylabel("Number of days")
axes[1].set_title("Stress shocks create a lower tail")
axes[1].grid(axis="y", alpha=0.25)
axes[1].legend(fontsize=8)

fig.suptitle(f"Illustrative simulation {CASE_SIMULATION}: market stress construction")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "appendix_case_market_stress.png", bbox_inches="tight")
plt.show()


chars = case_rank["chars"].copy()
fig, ax1 = plt.subplots(figsize=(10, 5), dpi=150)

x = np.arange(len(chars))
ax1.bar(x - 0.2, chars["D"], width=0.4, label="Total liabilities", color="#4C78A8")
ax1.bar(x + 0.2, chars["W"], width=0.4, label="Equity", color="#72B7B2")
ax1.set_ylabel("Balance-sheet value")
ax1.set_xticks(x)
ax1.set_xticklabels(chars["firm"], rotation=45, ha="right")
ax1.grid(axis="y", alpha=0.25)

ax2 = ax1.twinx()
ax2.plot(x, chars["beta"], marker="o", linewidth=1.8, color="#F58518", label="Beta")
ax2.set_ylabel("Market beta")

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
ax1.set_title(f"Illustrative simulation {CASE_SIMULATION}: firm characteristics")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "appendix_case_firm_characteristics.png", bbox_inches="tight")
plt.show()


def plot_liability_heatmap(ax, liabilities, firms, title, vmax):
    im = ax.imshow(liabilities, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(len(firms)))
    ax.set_xticklabels(firms, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(firms)))
    ax.set_yticklabels(firms, fontsize=7)
    ax.set_xlabel("Creditor")
    ax.set_ylabel("Debtor")
    ax.set_title(title)
    return im

low_liabilities = case_low["liabilities"]
high_liabilities = case_high["liabilities"]
vmax = high_liabilities.max()
low_exposure = low_liabilities.sum() / case_low["chars"]["W"].sum()
high_exposure = high_liabilities.sum() / case_high["chars"]["W"].sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=150)
im = plot_liability_heatmap(
    axes[0],
    low_liabilities,
    FIRMS,
    f"lambda = 0.10\ninterbank assets / equity = {low_exposure:.2f}",
    vmax=vmax,
)
plot_liability_heatmap(
    axes[1],
    high_liabilities,
    FIRMS,
    f"lambda = 0.90\ninterbank assets / equity = {high_exposure:.2f}",
    vmax=vmax,
)
fig.suptitle(f"Illustrative simulation {CASE_SIMULATION}: interbank liability matrix")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85)
cbar.set_label("Bilateral interbank liability")
fig.savefig(OUTPUT_DIR / "appendix_case_liability_matrix_heatmap.png", bbox_inches="tight")
plt.show()


def top_firms_by_rank(df, rank_col, k=5):
    return df.sort_values(rank_col).head(k)["firm"].to_list()

case_firms = case_rank["case_firms"].copy()
top5_table = pd.DataFrame(
    {
        "rank": np.arange(1, 6),
        "EN": top_firms_by_rank(case_firms, "network_rank", 5),
        "CoVaR": top_firms_by_rank(case_firms, "CoVaR_rank", 5),
        "SRISK": top_firms_by_rank(case_firms, "SRISK_rank", 5),
    }
)
top5_table.to_csv(OUTPUT_DIR / "appendix_case_top5_rankings_lambda_0_70.csv", index=False)
display(top5_table)


def network_stress_detail(pbar, pi, e, firm_index):
    baseline = clearing_en(e, pbar, pi)
    for scale in [0.45, 0.65, 0.85, 1.05, 1.25]:
        e_shocked = e.copy()
        e_shocked[firm_index] = max(0.0, e[firm_index] - scale * (e[firm_index] + 0.20 * pbar[firm_index]))
        shocked = clearing_en(e_shocked, pbar, pi)
        score = baseline.sum() - shocked.sum()
        if score > 1e-8 or scale == 1.25:
            return {
                "scale": scale,
                "baseline": baseline,
                "shocked": shocked,
                "payment_loss": baseline - shocked,
                "score": max(0.0, score),
                "e_shocked": e_shocked,
            }

    e_shocked = e.copy()
    e_shocked[firm_index] = -1.0 * pbar[firm_index]
    shocked = clearing_en(e_shocked, pbar, pi)
    return {
        "scale": np.nan,
        "baseline": baseline,
        "shocked": shocked,
        "payment_loss": baseline - shocked,
        "score": baseline.sum() - shocked.sum(),
        "e_shocked": e_shocked,
    }

stressed_firm_idx = int(np.where(FIRMS == CASE_STRESSED_FIRM)[0][0])
stress_result = network_stress_detail(
    case_stress["pbar"],
    case_stress["pi"],
    case_stress["e"],
    stressed_firm_idx,
)

payment_loss_df = pd.DataFrame(
    {
        "firm": FIRMS,
        "baseline_payment": stress_result["baseline"],
        "shocked_payment": stress_result["shocked"],
        "payment_loss": stress_result["payment_loss"],
    }
)
payment_loss_df["loss_type"] = np.where(payment_loss_df["firm"] == CASE_STRESSED_FIRM, "stressed firm", "spillover")
payment_loss_df.to_csv(OUTPUT_DIR / "appendix_case_payment_losses.csv", index=False)

spillover_df = payment_loss_df[payment_loss_df["firm"] != CASE_STRESSED_FIRM].copy()
spillover_df = spillover_df.sort_values("payment_loss", ascending=False)
affected_other_firms = int((spillover_df["payment_loss"] > 1e-8).sum())
spillover_loss = float(spillover_df["payment_loss"].sum())
own_loss = float(payment_loss_df.loc[payment_loss_df["firm"] == CASE_STRESSED_FIRM, "payment_loss"].iloc[0])

fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
ax.bar(spillover_df["firm"], spillover_df["payment_loss"], color="#4C78A8")
ax.set_ylabel("Payment loss")
ax.set_title(
    f"Spillover payment losses after stressing {CASE_STRESSED_FIRM} "
    f"(simulation {CASE_SIMULATION}, lambda = {CASE_STRESS_PROPORTION:.2f}, gamma = {stress_result['scale']})"
)
ax.text(
    0.99,
    0.95,
    f"own loss of stressed firm = {own_loss:.2f}\nspillover loss = {spillover_loss:.2f}\naffected other firms = {affected_other_firms}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    bbox=dict(facecolor="white", edgecolor="0.75", alpha=0.9),
)
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "appendix_case_spillover_payment_losses.png", bbox_inches="tight")
plt.show()

display(payment_loss_df.sort_values("payment_loss", ascending=False).round(4).head(10))
