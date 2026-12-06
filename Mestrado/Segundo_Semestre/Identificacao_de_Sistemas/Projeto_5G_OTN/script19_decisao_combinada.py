"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 19: Regra de decisao combinada (plano B + plano A)
==============================================================================

REGRA
    Se um evento APS for reportado no instante T_E = 100 s:
        - aguarda 30 s; estima o degrau d_hat (Kalman com estado aumentado,
          Q_D = 1e-7, do script 17);
        - compara com o degrau esperado Delta_exp (distancias da rota):
          |d_hat - Delta_exp| <= TOL  -> troca de rota (sem alarme)
          caso contrario              -> degradacao (ALARME)
    Se NAO houver evento APS: o CUSUM com reset (h = 155, plano A) decide.

TOLERANCIA
    TOL e ajustada em seeds de AJUSTE (40100+), como o percentil 95 de
    |d_hat - Delta_exp| em trocas de rota. Assim, a taxa de falso alarme em
    troca de rota e controlada pelo projeto, e nao pelo teste.

CENARIOS DE TESTE (seeds 60000+, separadas do ajuste)
    T1: troca de rota (Delta = 10 e 100 us), APS reportado.      Alvo: alarme baixo.
    T2: troca de rota + degradacao de 10%, APS reportado.        Alvo: alarme alto.
    T3: degradacao de 10% e de 5%, SEM APS (so CUSUM do plano A).  Alvo: alarme alto.

INCERTEZA DA ROTA
    Delta_exp = Delta_real + erro (desvio de 2 us, ~0,4 km de incerteza nos
    comprimentos de rota). Erro sorteado por rodada.

RESUMO DE LIMITACOES
    - Degradacao de capacidade muda a latencia de fila, e o estimador de degrau
      pode absorver parte desse efeito em d_hat. T2 mede isso diretamente.
    - Resultados dependem do modelo ARX identificado em uma semente saudavel.
==============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import script1_simulacao_fila as sim
import script17_degrau_rota as s17

TS = 0.02
T_E = 100.0
T_DEC = 30.0
DELTA_LISTA = [10.0, 100.0]        # us
SIGMA_ROTA_US = 2.0
H_OP = 155.0   # ponto de operacao fixado (protocolo, secao 8)
Q_D = 1e-7
SEEDS_AJUSTE = range(40100, 40200)
SEEDS_TESTE = range(70000, 70030)
ARQ = 'decisao_resultados.csv'
ETAPA = os.environ.get('ETAPA', 'todas')

sim.TS = TS
sim.T_TOTAL = 200.0
sim.T_FALHA = T_E
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0
s17.Q_D = Q_D

rng = np.random.default_rng(2026)


def cenario(seed, delta_us, degr_c=None, aps=True, rota_erro_us=0.0):
    """Gera uma rodada: degrau de rota (se delta_us), degradacao (se degr_c)."""
    sim.C_FALHA = degr_c if degr_c is not None else 10.0
    d = sim.simular(seed, com_falha=degr_c is not None)
    t = d['tempo_s'].values
    u = d['trafego_u'].values
    y = d['atraso_y'].values.copy()
    if delta_us:
        y[t >= T_E] += delta_us / 1000.0
    return t, u, y


def estimar(t, u, y):
    dh = s17.kalman_degrau(t, u, y, s17.th, s17.s2, s17.u_m, s17.y_m)
    idx = np.argmin(np.abs(t - (T_E + T_DEC)))
    return dh[idx] * 1000.0


KREF = 0.5
R_SENSOR = 0.01 ** 2


def inovacao(t, u, y, th, s2, u_m, y_m):
    """Inovacao nu e S do Kalman escalar do ARX (mesma formulacao do plano A)."""
    a1, b1, b2 = th
    Phi, Q, R = -a1, s2, R_SENSOR
    yc, uc = y - y_m, u - u_m
    N = len(yc)
    x, P = yc[0], R
    nu_v = np.full(N, np.nan)
    S_v = np.full(N, np.nan)
    for k in range(1, N - 1):
        xm = Phi * x + b1 * uc[k + 1] + b2 * uc[k]
        Pm = Phi * P * Phi + Q
        nu = yc[k + 1] - xm
        S = Pm + R
        K = Pm / S
        x = xm + K * nu
        P = Pm - K * Pm
        nu_v[k + 1] = nu
        S_v[k + 1] = S
    return nu_v, S_v


def cusum_reset(z, h):
    g = 0.0
    al = np.zeros(len(z), dtype=bool)
    for k in range(len(z)):
        if np.isnan(z[k]):
            continue
        g = max(0.0, g + z[k] - KREF)
        if g > h:
            al[k] = True
            g = 0.0
    return al


def cusum_alarme_pos(t, u, y):
    """Alarme do CUSUM com reset (h = 155, plano A) na janela de 15 s apos T_E."""
    nu, S = inovacao(t, u, y, s17.th, s17.s2, s17.u_m, s17.y_m)
    al = cusum_reset(nu / np.sqrt(S), H_OP)
    return bool(np.any(al & (t >= T_E) & (t <= T_E + 15.0)))


# -----------------------------------------------------------------------------
# 1. Ajuste da tolerancia (seeds separadas)
# -----------------------------------------------------------------------------
rows = []
if ETAPA in ('todas', 'ajuste'):
    for seed in SEEDS_AJUSTE:
        for dus in DELTA_LISTA:
            erro_rota = rng.normal(0, SIGMA_ROTA_US)
            delta_exp = dus + erro_rota
            t, u, y = cenario(seed, dus)
            dhat = estimar(t, u, y)
            rows.append(dict(etapa='ajuste', seed=seed, delta=dus, delta_exp=delta_exp,
                             dhat=dhat, resid=abs(dhat - delta_exp)))
    tol = float(np.percentile([r['resid'] for r in rows], 95))
    print(f"Tolerancia TOL = {tol:.1f} us (percentil 95 de |d_hat - Delta_exp| em trocas, ajuste)")
    pd.DataFrame(rows).to_csv('ajuste_tolerancia.csv', index=False)
else:
    tol = float(pd.read_csv('ajuste_tolerancia.csv').pipe(
        lambda d: np.percentile(d.resid, 95)))
    if os.environ.get('TOL'):
        tol = float(os.environ['TOL'])
    print(f"Tolerancia TOL = {tol:.1f} us (lida do ajuste ou fixada por TOL)")

# -----------------------------------------------------------------------------
# 2. Testes T1, T2, T3
# -----------------------------------------------------------------------------
res = {'T1_troca': [], 'T2_troca_degr10': [], 'T3_degr10_sem_APS': [], 'T3_degr5_sem_APS': []}
for seed in SEEDS_TESTE:
    if ETAPA not in ('todas', 'teste'):
        break
    for dus in DELTA_LISTA:                      # T1: troca de rota, APS reportado
        erro_rota = rng.normal(0, SIGMA_ROTA_US)
        t, u, y = cenario(seed, dus)
        dhat = estimar(t, u, y)
        alarme = abs(dhat - (dus + erro_rota)) > tol
        res['T1_troca'].append(dict(seed=seed, delta=dus, dhat=dhat, alarme=alarme))
    t, u, y = cenario(seed, 100.0, degr_c=9.0)  # T2: troca de 100 us + degradacao 10%
    dhat = estimar(t, u, y)
    alarme = abs(dhat - (100.0 + rng.normal(0, SIGMA_ROTA_US))) > tol
    res['T2_troca_degr10'].append(dict(seed=seed, dhat=dhat, alarme=alarme))
    for nome, c in [('T3_degr10_sem_APS', 9.0), ('T3_degr5_sem_APS', 9.5)]:
        t, u, y = cenario(seed, 0.0, degr_c=c)
        res[nome].append(dict(seed=seed, alarme=cusum_alarme_pos(t, u, y)))

# -----------------------------------------------------------------------------
# 3. Resumo
# -----------------------------------------------------------------------------
if ETAPA in ('todas', 'teste'):
    print(f"\nResultados ({len(list(SEEDS_TESTE))} seeds de teste):")
    t1 = pd.DataFrame(res['T1_troca'])
    print(f"T1 troca de rota (APS): alarme falso em {100*t1.alarme.mean():.1f}% das rodadas "
          f"(n = {len(t1)}; por degrau: " +
          ", ".join(f"{d:.0f} us = {100*g.alarme.mean():.1f}%" for d, g in t1.groupby('delta')) + ")")
    t2 = pd.DataFrame(res['T2_troca_degr10'])
    print(f"T2 troca + degradacao 10% (APS): alarme em {100*t2.alarme.mean():.1f}% (n = {len(t2)})")
    for nome in ['T3_degr10_sem_APS', 'T3_degr5_sem_APS']:
        t3 = pd.DataFrame(res[nome])
        print(f"{nome.replace('_', ' ')}: alarme em {100*t3.alarme.mean():.1f}% (n = {len(t3)})")
    pd.concat([t1.assign(cenario='T1'), t2.assign(cenario='T2', delta=100.0),
               pd.DataFrame(res['T3_degr10_sem_APS']).assign(cenario='T3_10'),
               pd.DataFrame(res['T3_degr5_sem_APS']).assign(cenario='T3_5')]
              ).to_csv('decisao_teste_resultados.csv', index=False)