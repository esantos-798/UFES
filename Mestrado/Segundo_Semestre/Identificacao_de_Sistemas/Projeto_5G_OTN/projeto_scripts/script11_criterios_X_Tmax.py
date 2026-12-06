"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 11: Deteccao com criterios de avaliacao X (severidade) e T_max
==============================================================================

CRITERIOS (definidos pelo usuario)
    X     = severidade minima: queda de capacidade de 10% (10 -> 9 Gbps). A tentativa
            mais agressiva usa 5% (10 -> 9,5 Gbps).
    T_max = 15 s: horizonte maximo para o primeiro alarme (referencia: prazos de
            reporte e normalizacao da G.7710, conforme informado pelo usuario).
    FP    = fracao do tempo saudavel em alarme: alvo de 5%.
    FN    = fracao das falhas com severidade X sem alarme em ate T_max. Alvo: zero.

PROTOCOLO (sem vazamento entre calibracao e teste)
    1. Modelo: ARX(1,2,0) identificado por MQ em uma semente SAUDAVEL de calibracao
       (CAL_SEED), janela 0-60 s, com a convencao das aulas.
    2. Limiar: calibrado sobre N_CAL rodadas SAUDAVEIS (semente distinta), amostras
       apos o aquecimento do filtro, como o quantil 95% da estatistica de inovacao.
       Assim, o FP alvo de 5% e imposto na calibracao, e nao escolhido depois do teste.
    3. Teste: N_TEST rodadas SAUDAVEIS novas (medem o FP real e o numero de alarmes
       por hora) e N_TEST rodadas COM falha de severidade X (medem FN e latencia).

ESTATISTICA DE DETECCAO
    NIS em janela de W = 5 s: media de nu^2/S na janela (inovacao do Kalman escalar,
    Q = sigma^2 do modelo, R = (0,01 ms)^2 = ruido do sensor, como no Script 10).

LIMITACOES
    - O modelo e ajustado em uma unica semente saudavel (calibracao). Se a dinamica
      variar entre sementes, o FP real pode diferir do alvo; o teste em sementes novas
      mede isso.
    - Nao ha persistencia nem histerese: o alarme e instantaneo. Isso mostra quantos
      alarmes falsos isolados a estatistica produz, o que orienta a regra de disparo.
==============================================================================
"""

import sys
import json
import numpy as np
import pandas as pd
import script1_simulacao_fila as sim

TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TS = TS_MS / 1000.0
T_TOTAL = 200.0                 # duracao de cada rodada [s]
T_FALHA = 100.0                 # instante da falha nas rodadas com falha [s]
X_LISTA = {"10%": 9.0, "5%": 9.5}   # queda de capacidade: 10 -> 9 Gbps e 10 -> 9,5 Gbps
T_MAX = 15.0
W_S = 5.0
FP_ALVO = 0.05
CAL_SEED = 999
N_CAL, N_TEST = 20, 30
R_SENSOR = 0.01 ** 2            # ms^2
AQUEC = 10.0                    # s descartados no inicio das rodadas (aquecimento do filtro)

sim.TS = TS
sim.T_TOTAL = T_TOTAL
sim.T_FALHA = T_FALHA
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0


def rodada(seed, c_falha=None):
    sim.C_FALHA = c_falha if c_falha is not None else 10.0
    d = sim.simular(seed, com_falha=c_falha is not None)
    return d['tempo_s'].values, d['trafego_u'].values, d['atraso_y'].values


def identificar_arx12(t, u, y):
    """ARX(1,2,0) em convencao das aulas, por MQ, janela 0-60 s."""
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    k0 = 2
    P = np.column_stack([-yy[k0 - 1:-1], uu[k0:], uu[k0 - 1:-1]])   # psi = [-y(k-1), u(k), u(k-1)]
    Y = yy[k0:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    s2 = np.mean((Y - P @ th) ** 2)
    return th, s2, u[w].mean(), y[w].mean()


def estatistica(t, u, y, th, s2, u_m, y_m):
    """Kalman escalar do ARX(1,2,0): Phi = -a1, Gamma = (b1, b2), R = ruido do sensor.
    Retorna a estatistica NIS em janela W (mesma escala de tempo que t)."""
    a1, b1, b2 = th
    Phi = -a1
    Q, R = s2, R_SENSOR
    yc, uc = y - y_m, u - u_m
    N = len(yc)
    x, P = yc[0], R
    nis = np.full(N, np.nan)
    for k in range(1, N - 1):
        xm = Phi * x + b1 * uc[k] + (b2 * uc[k - 1] if k >= 1 else 0.0)
        Pm = Phi * P * Phi + Q
        nu = yc[k + 1] - xm
        S = Pm + R
        K = Pm / S
        x = xm + K * nu
        P = Pm - K * Pm
        nis[k + 1] = nu * nu / S
    W = int(round(W_S / TS))
    return pd.Series(nis).rolling(W, min_periods=W).mean().values


# =============================================================================
# 1. Modelo (calibracao saudavel)
# =============================================================================
t_c, u_c, y_c = rodada(CAL_SEED)
th, s2, u_m, y_m = identificar_arx12(t_c, u_c, y_c)
print(f"Modelo ARX(1,2,0) em Ts = {TS_MS} ms (semente {CAL_SEED}, 0-60 s): "
      f"a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), sigma^2 = {s2:.3e}")

# =============================================================================
# 2. Limiar: quantil (1 - FP_ALVO) da estatistica em rodadas saudaveis de calibracao
# =============================================================================
amostras_cal = []
for i in range(N_CAL):
    t, u, y = rodada(5000 + i)
    st = estatistica(t, u, y, th, s2, u_m, y_m)
    amostras_cal.append(st[(t >= AQUEC) & ~np.isnan(st)])
amostras_cal = np.concatenate(amostras_cal)
thr = float(np.quantile(amostras_cal, 1 - FP_ALVO))
print(f"Limiar calibrado para FP alvo de {100*FP_ALVO:.0f}% do tempo saudavel: {thr:.3f} "
      f"(calibracao: {N_CAL} rodadas saudaveis)")

# =============================================================================
# 3. Teste em rodadas novas: falso positivo e alarmes/hora
# =============================================================================
fp_frac, fp_eventos_h = [], []
for i in range(N_TEST):
    t, u, y = rodada(7000 + i)
    st = estatistica(t, u, y, th, s2, u_m, y_m)
    m = (t >= AQUEC) & ~np.isnan(st)
    al = st[m] > thr
    fp_frac.append(al.mean())
    bordas = np.sum(np.diff(np.r_[0, al.astype(int)]) == 1)
    fp_eventos_h.append(bordas / ((T_TOTAL - AQUEC) / 3600.0))
print(f"\nTeste saudavel ({N_TEST} rodadas novas): FP medido = {100*np.mean(fp_frac):.2f}% do tempo "
      f"(alvo {100*FP_ALVO:.0f}%) | alarmes falsos isolados = {np.mean(fp_eventos_h):.1f} por hora")

# =============================================================================
# 4. Teste com falhas: FN em T_max e latencia de deteccao, por severidade X
# =============================================================================
print("\nFalhas (T_max = 15 s): ")
print(" X (queda) | FN (sem alarme em T_max) | latencia mediana [s] | p90 [s]")
for nome, c in X_LISTA.items():
    lat = []
    for i in range(N_TEST):
        t, u, y = rodada(9000 + i, c_falha=c)
        st = estatistica(t, u, y, th, s2, u_m, y_m)
        janela = (t >= T_FALHA) & (t <= T_FALHA + T_MAX) & ~np.isnan(st)
        idx = np.where(janela & (st > thr))[0]
        lat.append(t[idx[0]] - T_FALHA if len(idx) else np.nan)
    lat = np.array(lat)
    fn = np.mean(np.isnan(lat))
    lat_ok = lat[~np.isnan(lat)]
    med = np.median(lat_ok) if len(lat_ok) else float('nan')
    p90 = np.quantile(lat_ok, 0.9) if len(lat_ok) else float('nan')
    print(f" {nome:>9} | {100*fn:23.1f}% | {med:20.2f} | {p90:.2f}")

print("\nObservacao: FN = 0% significa que todas as falhas foram detectadas em ate 15 s.")
