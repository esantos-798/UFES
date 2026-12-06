"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 15: Taxa de alarmes falsos em muitas horas de regime saudavel (CUSUM com reset)
==============================================================================

OBJETIVO
    Medir a taxa de alarmes falsos do CUSUM com reset (script 14) com dados
    suficientes para estimar taxas da ordem de 1 alarme por dia. O script 14
    usava 120 rodadas de 190 s (cerca de 6 h), o que nao basta para isso.

PROTOCOLO
    - Modelo ARX(1,2,0) e limiares fixos, iguais aos do script 14 (sem recalibrar),
      para que o resultado seja uma medida de desempenho e nao um ajuste.
    - N_SIMS rodadas SAUDAVEIS independentes de 1 hora cada (seeds distintas da
      calibracao e dos testes do script 14). Total de horas = N_SIMS.
    - Para cada limiar h, conta-se o numero de alarmes e calcula-se a taxa por
      hora com intervalo de confianca de 95% (Poisson exato).
    - Salva o resultado de cada rodada, para retomar se a execucao for interrompida.

INTERPRETACAO
    Com N horas e taxa lambda, o numero esperado de eventos e N * lambda.
    Para 1 alarme por dia (lambda = 1/24 por hora) e 100 horas, o esperado e ~4
    eventos: o intervalo de confianca sera largo. Se o resultado der zero eventos
    em 100 h, a taxa de 1/dia fica compativel com zero, e o intervalo superior
    informa o limite.
==============================================================================
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2
import script1_simulacao_fila as sim

TS = 0.02
T_TOTAL = 3600.0                  # 1 hora por rodada
T_FALHA = 1e9                     # sem falha
N_SIMS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED0 = 20000                     # seeds distintas da calibracao (999, 5000...) e dos testes (7000...)
H_LISTA = [130.0, 140.0, 150.0, 160.0, 170.0, 180.0]
ARQ = 'long_saude_grade_fina.csv'
KREF = 0.5
R_SENSOR = 0.01 ** 2
AQUEC = 10.0
W = int(round(5.0 / TS))
CAL_SEED = 999
N_CAL_SAUDE = 40
ARQ = 'long_saude_grade_fina.csv'  # grade fina h = 95 a 125 (modelo = mediana 5000-5019; Kalman com indexacao corrigida)

sim.TS = TS
sim.T_TOTAL = T_TOTAL
sim.T_FALHA = T_FALHA
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0
sim.C_FALHA = 10.0


def rodada(seed, dur=None):
    sim.T_TOTAL = dur if dur is not None else T_TOTAL
    d = sim.simular(seed, com_falha=False)
    sim.T_TOTAL = T_TOTAL
    return d['tempo_s'].values, d['trafego_u'].values, d['atraso_y'].values


def identificar(t, u, y):
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    P = np.column_stack([-yy[1:-1], uu[2:], uu[1:-1]])
    Y = yy[2:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    return th, np.mean((Y - P @ th) ** 2), u[w].mean(), y[w].mean()


def inovacao_z(t, u, y, th, s2, u_m, y_m):
    a1, b1, b2 = th
    Phi, Q, R = -a1, s2, R_SENSOR
    yc, uc = y - y_m, u - u_m
    N = len(yc)
    x, P = yc[0], R
    z = np.full(N, np.nan)
    for k in range(1, N - 1):
        xm = Phi * x + b1 * uc[k + 1] + b2 * uc[k]
        Pm = Phi * P * Phi + Q
        nu = yc[k + 1] - xm
        S = Pm + R
        K = Pm / S
        x = xm + K * nu
        P = Pm - K * Pm
        z[k + 1] = nu / np.sqrt(S)
    return z


def cusum_reset_eventos(z, h, mask):
    """Numero de alarmes (bordas) do CUSUM com reset, contados so onde mask e True."""
    g = 0.0
    ev = 0
    alarme_prev = False
    for k in range(len(z)):
        if np.isnan(z[k]):
            alarme_prev = False
            continue
        g = max(0.0, g + z[k] - KREF)
        disparo = False
        if g > h:
            disparo = True
            g = 0.0
        if disparo and mask[k] and not alarme_prev:
            ev += 1
        alarme_prev = disparo
    return ev


def poisson_ic(k, t):
    """Intervalo de confianca exato de 95% para taxa de Poisson (eventos k em tempo t)."""
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / t, hi / t


# -----------------------------------------------------------------------------
# 1. Modelo: mesma identificacao do script 14 (seed de calibracao)
# -----------------------------------------------------------------------------
_cal = [identificar(*rodada(sem, dur=200.0)) for sem in range(5000, 5020)]
th = np.median(np.array([c[0] for c in _cal]), axis=0)
s2 = float(np.median([c[1] for c in _cal]))
u_m = float(np.median([c[2] for c in _cal]))
y_m = float(np.median([c[3] for c in _cal]))
print(f"ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), sigma^2 = {s2:.3e}", flush=True)

# -----------------------------------------------------------------------------
# 2. Rodadas longas, uma seed por vez, com resultado salvo a cada rodada
# -----------------------------------------------------------------------------
feitas = set()
if os.path.exists(ARQ):
    feitas = set(pd.read_csv(ARQ)['seed'].tolist())
    print(f"Retomando: {len(feitas)} rodadas ja feitas.", flush=True)

for i in range(N_SIMS):
    seed = SEED0 + i
    if seed in feitas:
        continue
    t, u, y = rodada(seed)
    z = inovacao_z(t, u, y, th, s2, u_m, y_m)
    mask = t >= AQUEC
    linha = {'seed': seed, 'horas': (T_TOTAL - AQUEC) / 3600.0}
    for h in H_LISTA:
        linha[f'eventos_h{int(h)}'] = cusum_reset_eventos(z, h, mask)
    pd.DataFrame([linha]).to_csv(ARQ, mode='a', header=not os.path.exists(ARQ), index=False)
    print(f"rodada {i+1}/{N_SIMS} (seed {seed}) concluida", flush=True)

# -----------------------------------------------------------------------------
# 3. Agregacao
# -----------------------------------------------------------------------------
res = pd.read_csv(ARQ)
horas = res['horas'].sum()
print(f"\nTotal: {len(res)} rodadas, {horas:.1f} horas de regime saudavel.")
print(f"{'h':>6} | {'eventos':>7} | {'alarmes/h':>9} | {'IC 95% (alarmes/h)':>22} | {'alarmes/dia':>11}")
for h in H_LISTA:
    k = int(res[f'eventos_h{int(h)}'].sum())
    lam = k / horas
    lo, hi = poisson_ic(k, horas)
    print(f"{h:6.0f} | {k:7d} | {lam:9.3f} | [{lo:7.3f}, {hi:7.3f}] | {24*lam:11.2f}")
print("\nReferencia para 1 alarme por dia: 0,042 por hora.")