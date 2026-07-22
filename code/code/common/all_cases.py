"""
Registry of all 6 demand-model cases for the bandit queue experiment.

Each case has:
  main      – well-separated instance (larger revenue gap)
  nearcrit  – near-critical instance  (smaller gap, harder learning)

Case IDs (used as file-name prefixes)
--------------------------------------
  logpow   – Logistic utility + Power-concave congestion    (Cell 0, Case B)
  logstep  – Logistic utility + Stepwise congestion         (Cell 0, Case C)
  expmult  – Exponential utility + Multiplicative           (Cell 4, Case A)
  exppiece – Exponential utility + Piecewise (step in p)   (Cell 4, Case B)
  unifjump – Uniform utility + Interaction-Jump             (Cell 6, Case A)
  unifsig  – Uniform utility + Interaction-Sigmoid          (Cell 6, Case B)
"""

import math
import numpy as np

from .generic_env import GenericQueueEnv


# ── utility survival functions ─────────────────────────────────────────────

def _logistic_surv(muU, sU):
    """P(U > x) for U ~ Logistic(muU, sU)."""
    def _f(x):
        z = (x - muU) / sU
        if z >  50: return 0.0
        if z < -50: return 1.0
        return 1.0 / (1.0 + math.exp(z))
    return _f


def _exp_surv(lambda_u):
    """P(U > x) for U ~ Exp(lambda_u)."""
    def _f(x):
        if x <= 0: return 1.0
        y = -lambda_u * x
        if y < -700: return 0.0
        return math.exp(y)
    return _f


def _unif_surv(aU, bU):
    """P(U > x) for U ~ Unif(aU, bU)."""
    def _f(x):
        if x <= aU: return 1.0
        if x >= bU: return 0.0
        return (bU - x) / (bU - aU)
    return _f


def _sigmoid(x):
    if x >  50: return 1.0
    if x < -50: return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ── case factories ─────────────────────────────────────────────────────────

# ── logpow ────────────────────────────────────────────────────────────────
def make_logpow(K=50, a=0.1, kappa=0.7,
                muU=1.40, sU=0.7,
                Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25):
    """Logistic utility + Power-concave congestion: h(p,q)=p+a·q^κ."""
    surv = _logistic_surv(muU, sU)
    def h(p, q): return p + a * (q ** kappa)
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'logpow(κ={kappa},a={a})')


# ── logstep ───────────────────────────────────────────────────────────────
def make_logstep(K=50, h1=0.01, h2=0.05, q0=8,
                 muU=1.40, sU=0.7,
                 Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25):
    """Logistic utility + Stepwise congestion: h=p+h1·q+h2·(q−q0)+."""
    surv = _logistic_surv(muU, sU)
    def h(p, q): return p + h1 * q + h2 * max(q - q0, 0.0)
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'logstep(h2={h2})')


# ── expmult ───────────────────────────────────────────────────────────────
def make_expmult(K=50, a=0.012, lambda_u=0.35,
                 Lambda=3.0, p_l=1.25, p_h=6.0, mu_server=1.75):
    """Exponential utility + Multiplicative: h(p,q)=p·(1+a·q)."""
    surv = _exp_surv(lambda_u)
    def h(p, q): return p * (1.0 + a * q)
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'expmult(a={a})')


# ── exppiece ──────────────────────────────────────────────────────────────
def make_exppiece(K=50, gamma=1.8, q0=6, a_lin=0.012, lambda_u=0.35,
                  Lambda=3.0, p_l=1.25, p_h=6.0, mu_server=1.75):
    """Exponential utility + Piecewise: h=p+γ·p·1(q>q0)+a·q."""
    surv = _exp_surv(lambda_u)
    def h(p, q): return p + gamma * p * (1.0 if q > q0 else 0.0) + a_lin * q
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'exppiece(γ={gamma})')


# ── unifjump ──────────────────────────────────────────────────────────────
def make_unifjump(K=30, a=0.080, Delta=0.40, q0=6,
                  aU=0.0, bU=3.6,
                  Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25):
    """Uniform utility + Interaction-Jump: h=p+a·q+Δ·(p−pl)·1(q≥q0)."""
    surv = _unif_surv(aU, bU)
    def h(p, q):
        return p + a * q + (Delta * (p - p_l) if q >= q0 else 0.0)
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'unifjump(Δ={Delta})')


# ── unifsig ───────────────────────────────────────────────────────────────
def make_unifsig(K=30, a=0.080, Delta=0.45, q0=6, s=1.5,
                 aU=0.0, bU=3.6,
                 Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25):
    """Uniform utility + Interaction-Sigmoid: h=p+a·q+Δ·(p−pl)·σ((q−q0)/s)."""
    surv = _unif_surv(aU, bU)
    def h(p, q):
        return p + a * q + Delta * (p - p_l) * _sigmoid((q - q0) / s)
    return GenericQueueEnv(surv, h, Lambda, p_l, p_h, mu_server, K,
                           name=f'unifsig(Δ={Delta})')


# ── global registry ────────────────────────────────────────────────────────

CASES = {
    # ── Logistic + Power Concave ─────────────────────────────────────────
    'logpow': {
        'label':     'Logistic + Power Concave',
        'main':      lambda K=50: make_logpow(K=K, kappa=0.7, a=0.1),
        'nearcrit':  lambda K=50: make_logpow(K=K, kappa=0.4, a=0.1),
        'nc_desc':   r'near-crit ($\kappa=0.4$, gap$\approx$0.00034)',
        'K_default': 50,
        'K_values':  (20, 50, 100, 200),
    },
    # ── Logistic + Stepwise ──────────────────────────────────────────────
    'logstep': {
        'label':     'Logistic + Stepwise',
        'main':      lambda K=50: make_logstep(K=K, h2=0.05),
        'nearcrit':  lambda K=50: make_logstep(K=K, h2=0.020),
        'nc_desc':   r'near-crit ($h_2=0.020$, gap$\approx$0.00085)',
        'K_default': 50,
        'K_values':  (20, 50, 100, 200),
    },
    # ── Exponential + Multiplicative ─────────────────────────────────────
    # near-crit: a=0.010 → tau*=4, gap≈0.000164 (8× smaller than main)
    'expmult': {
        'label':     'Exponential + Multiplicative',
        'main':      lambda K=50: make_expmult(K=K, a=0.012),
        'nearcrit':  lambda K=50: make_expmult(K=K, a=0.010),
        'nc_desc':   r'near-crit ($a=0.010$, gap$\approx$0.00016)',
        'K_default': 50,
        'K_values':  (20, 50, 100, 200),
    },
    # ── Exponential + Piecewise ──────────────────────────────────────────
    # near-crit: q0=8 (jump threshold further out) → tau*=5, gap≈0.00175
    'exppiece': {
        'label':     'Exponential + Piecewise',
        'main':      lambda K=50: make_exppiece(K=K, gamma=1.8, q0=6),
        'nearcrit':  lambda K=50: make_exppiece(K=K, gamma=1.8, q0=8),
        'nc_desc':   r'near-crit ($q_0=8$, gap$\approx$0.00175)',
        'K_default': 50,
        'K_values':  (20, 50, 100, 200),
    },
    # ── Uniform + Interaction-Jump ────────────────────────────────────────
    # near-crit: Lambda=3.0 → tau*=2, gap≈0.00079 (9× smaller than main)
    'unifjump': {
        'label':     'Uniform + Interaction-Jump',
        'main':      lambda K=30: make_unifjump(K=K, Delta=0.40, Lambda=4.0),
        'nearcrit':  lambda K=30: make_unifjump(K=K, Delta=0.40, Lambda=3.0),
        'nc_desc':   r'near-crit ($\Lambda=3.0$, gap$\approx$0.00079)',
        'K_default': 30,
        'K_values':  (10, 20, 30, 60),
    },
    # ── Uniform + Interaction-Sigmoid ─────────────────────────────────────
    # near-crit: Lambda=3.0, Delta=0.10 → tau*=2, gap≈0.00550 (5× smaller)
    'unifsig': {
        'label':     'Uniform + Interaction-Sigmoid',
        'main':      lambda K=30: make_unifsig(K=K, Delta=0.45, Lambda=4.0),
        'nearcrit':  lambda K=30: make_unifsig(K=K, Delta=0.10, Lambda=3.0),
        'nc_desc':   r'near-crit ($\Lambda=3.0,\,\Delta=0.10$, gap$\approx$0.00550)',
        'K_default': 30,
        'K_values':  (10, 20, 30, 60),
    },
}
