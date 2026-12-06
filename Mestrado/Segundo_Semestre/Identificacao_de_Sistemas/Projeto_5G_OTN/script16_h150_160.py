"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 16: Latencia e FN do CUSUM com reset para limiares altos (200 a 300)
==============================================================================

OBJETIVO
    Medir o custo em latencia e em falhas perdidas (FN) dos limiares que
    atendem a meta de cerca de 1 alarme falso por dia (script 15).

PROTOCOLO
    - Mesmo modelo ARX(1,2,0) e mesmo KREF do script 14 (sem recalibrar).
    - Para cada rodada com falha (X = 10% e X = 5%), calcula-se a inovacao
      uma vez e avalia-se o CUSUM com reset para cada limiar h.
    - FN = fracao de falhas sem alarme em T_max = 15 s apos a falha.
    - Resultado salvo por rodada; retoma se interrompido (rodar em lotes curtos).
==============================================================================
"""

import sys
import os
import numpy as np
import pandas as pd
import script1_simulacao_fila as sim

TS = 0.02
T_TOTAL, T_FALHA = 200.0, 100.0
X_LISTA = {"10%": 9.0, "5%": 9.5}
T_MAX = 15.0
H_LISTA = [150.0, 155.0, 160.0]
KREF = 0.5
R_SENSOR = 0.01 ** 2
CAL_SEED = 999
N_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 120
ARQ = 'falhas_h150_160_resultados.csv'

sim.TS = TS
sim.T_TOTAL = T_TOTAL
sim.T_FALHA = T_FALHA
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0


def rodada(seed, c_falha=None):
    sim.C_FALHA = c_falha if c_falha is not None else 10.0
    d = sim.simular(seed, com_falha=c_falha is not None)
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


def primeiro_alarme_cusum(z, h, t):
    """Latencia do primeiro alarme do CUSUM com reset apos T_FALHA, dentro de T_MAX."""
    g = 0.0
    for k in range(len(z)):
        if np.isnan(z[k]):
            continue
        g = max(0.0, g + z[k] - KREF)
        if g > h:
            g = 0.0
            if T_FALHA <= t[k] <= T_FALHA + T_MAX:
                return t[k] - T_FALHA
    return np.nan


# -----------------------------------------------------------------------------
# 1. Modelo (mesma identificacao dos scripts 14 e 15)
# -----------------------------------------------------------------------------
_cal = [identificar(*rodada(sem)) for sem in range(5000, 5020)]
th = np.median(np.array([c[0] for c in _cal]), axis=0)
s2 = float(np.median([c[1] for c in _cal]))
u_m = float(np.median([c[2] for c in _cal]))
y_m = float(np.median([c[3] for c in _cal]))
print(f"ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), sigma^2 = {s2:.3e}", flush=True)

# -----------------------------------------------------------------------------
# 2. Rodadas com falha, retomaveis
# -----------------------------------------------------------------------------
feitas = set()
if os.path.exists(ARQ):
    d0 = pd.read_csv(ARQ)
    feitas = set(zip(d0['X'], d0['i']))
    print(f"Retomando: {len(feitas)} pares (X, rodada) ja feitos.", flush=True)

for nome, c in X_LISTA.items():
    for i in range(N_TEST):
        if (nome, i) in feitas:
            continue
        t, u, y = rodada(9000 + i, c_falha=c)
        z = inovacao_z(t, u, y, th, s2, u_m, y_m)
        linha = {'X': nome, 'i': i}
        for h in H_LISTA:
            linha[f'lat_h{int(h)}'] = primeiro_alarme_cusum(z, h, t)
        pd.DataFrame([linha]).to_csv(ARQ, mode='a', header=not os.path.exists(ARQ), index=False)
    print(f"X = {nome}: {N_TEST} rodadas concluidas", flush=True)

# -----------------------------------------------------------------------------
# 3. Agregacao
# -----------------------------------------------------------------------------
res = pd.read_csv(ARQ)
print(f"\n{'X':>5} | {'h':>5} | {'FN em 15 s':>12} | {'lat. mediana [s]':>17} | {'p90 [s]':>8}")
for nome in X_LISTA:
    sub = res[res.X == nome]
    for h in H_LISTA:
        lat = sub[f'lat_h{int(h)}'].values
        fn = np.mean(np.isnan(lat))
        ok = lat[~np.isnan(lat)]
        med = np.median(ok) if len(ok) else np.nan
        p90 = np.quantile(ok, 0.9) if len(ok) else np.nan
        print(f"{nome:>5} | {h:5.0f} | {100*fn:5.1f}% ({int(np.sum(np.isnan(lat)))}/{len(lat)}) | "
              f"{med:17.2f} | {p90:8.2f}")
