"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 12: Regra de persistencia para o alarme e curva de compromisso
==============================================================================

PROBLEMA
    O script 11 mostrou que o alarme instantaneo, com FP de 5% do tempo saudavel,
    gera cerca de 130 alarmes falsos por hora. Esse numero e inviavel para o
    operador, mesmo que a fracao de tempo em alarme seja pequena.

REGRA
    O alarme so dispara quando a estatistica NIS fica acima do limiar durante k
    segundos consecutivos (alarme_t = min(NIS[t-k+1..t]) > limiar).

PROTOCOLO
    Para cada k, o limiar e recalibrado nas rodadas saudaveis de calibracao para
    que a fracao de tempo em alarme seja FP_ALVO = 5%. Assim, todas as regras
    sao comparadas no MESMO alvo de falso positivo em tempo, e a diferenca passa a
    estar apenas na frequencia de alarmes e na latencia.
    Depois, em rodadas novas: alarmes falsos por hora (eventos), e para as falhas
    de X = 10% e X = 5%: FN em T_max = 15 s e latencia.

SAIDA
    Tabela de compromisso por k (persistencia em s) e uma figura com
    alarmes/hora x latencia mediana.
==============================================================================
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import script1_simulacao_fila as sim

TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TS = TS_MS / 1000.0
T_TOTAL, T_FALHA = 200.0, 100.0
X_LISTA = {"10%": 9.0, "5%": 9.5}
T_MAX, W_S, FP_ALVO = 15.0, 5.0, 0.05
CAL_SEED, N_CAL, N_TEST = 999, 20, 30
R_SENSOR = 0.01 ** 2
AQUEC = 10.0
PERSISTENCIAS_S = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]    # 0 = alarme instantaneo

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
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    k0 = 2
    P = np.column_stack([-yy[k0 - 1:-1], uu[k0:], uu[k0 - 1:-1]])
    Y = yy[k0:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    return th, np.mean((Y - P @ th) ** 2), u[w].mean(), y[w].mean()


def estatistica(t, u, y, th, s2, u_m, y_m):
    a1, b1, b2 = th
    Phi, Q, R = -a1, s2, R_SENSOR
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


def alarme(st, thr, k_amostras):
    """Alarme com persistencia: todas as k ultimas amostras acima do limiar."""
    if k_amostras <= 1:
        return st > thr
    mn = pd.Series(st).rolling(k_amostras, min_periods=k_amostras).min().values
    return mn > thr


def eventos(mask):
    return int(np.sum(np.diff(np.r_[0, mask.astype(int)]) == 1))


# -----------------------------------------------------------------------------
# 1. Modelo e rodadas de calibracao
# -----------------------------------------------------------------------------
t_c, u_c, y_c = rodada(CAL_SEED)
th, s2, u_m, y_m = identificar_arx12(t_c, u_c, y_c)
print(f"Ts = {TS_MS} ms | ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), "
      f"sigma^2 = {s2:.3e}")

st_cal = []
for i in range(N_CAL):
    t, u, y = rodada(5000 + i)
    st_cal.append((t, estatistica(t, u, y, th, s2, u_m, y_m)))

# -----------------------------------------------------------------------------
# 2. Rodadas de teste (saudaveis e com falha), reutilizadas para todas as regras
# -----------------------------------------------------------------------------
st_test = []
for i in range(N_TEST):
    t, u, y = rodada(7000 + i)
    st_test.append((t, estatistica(t, u, y, th, s2, u_m, y_m)))

st_fal = {}
for nome, c in X_LISTA.items():
    lista = []
    for i in range(N_TEST):
        t, u, y = rodada(9000 + i, c_falha=c)
        lista.append((t, estatistica(t, u, y, th, s2, u_m, y_m)))
    st_fal[nome] = lista


# -----------------------------------------------------------------------------
# 3. Para cada persistencia: calibrar limiar para FP = 5% em tempo e avaliar
# -----------------------------------------------------------------------------
linhas = []
for pers in PERSISTENCIAS_S:
    k = max(1, int(round(pers / TS)))
    # calibracao: menor limiar cuja fracao de tempo em alarme (calibracao) <= FP_ALVO
    todas = np.concatenate([st[(t >= AQUEC) & ~np.isnan(st)] for t, st in st_cal])
    grade = np.quantile(todas, np.linspace(0.5, 0.99999, 3000))
    thr = grade[-1]
    for g in grade:
        fp = np.mean(np.concatenate([alarme(st, g, k)[(t >= AQUEC) & ~np.isnan(st)]
                                     for t, st in st_cal]))
        if fp <= FP_ALVO:
            thr = g
            break

    # teste saudavel: FP em tempo e alarmes por hora
    fp_t, ev_h = [], []
    for t, st in st_test:
        m = (t >= AQUEC) & ~np.isnan(st)
        al = alarme(st, thr, k)[m]
        fp_t.append(al.mean())
        ev_h.append(eventos(al) / ((T_TOTAL - AQUEC) / 3600.0))

    # falhas: FN em T_max e latencia
    res = {}
    for nome in X_LISTA:
        lat = []
        for t, st in st_fal[nome]:
            janela = (t >= T_FALHA) & (t <= T_FALHA + T_MAX) & ~np.isnan(st)
            al = alarme(st, thr, k) & janela
            idx = np.where(al)[0]
            lat.append(t[idx[0]] - T_FALHA if len(idx) else np.nan)
        lat = np.array(lat)
        ok = lat[~np.isnan(lat)]
        res[nome] = (100 * np.mean(np.isnan(lat)),
                     np.median(ok) if len(ok) else np.nan,
                     np.quantile(ok, 0.9) if len(ok) else np.nan)

    linhas.append(dict(pers=pers, thr=thr, fp=100 * np.mean(fp_t), ev_h=np.mean(ev_h),
                       fn10=res["10%"][0], lat10=res["10%"][1], p90_10=res["10%"][2],
                       fn5=res["5%"][0], lat5=res["5%"][1], p90_5=res["5%"][2]))

df = pd.DataFrame(linhas)
df.to_csv(f'persistencia_Ts{TS_MS}ms.csv', index=False)

print(f"\nFP alvo = {100*FP_ALVO:.0f}% do tempo saudavel (calibrado por regra); teste em {N_TEST} rodadas novas")
print(" persist. [s] | limiar | FP medido [%] | alarmes/h | FN 10% | lat. med 10% [s] | p90 10% | "
      "FN 5% | lat. med 5% [s] | p90 5%")
for _, r in df.iterrows():
    print(f" {r.pers:10.1f} | {r.thr:6.2f} | {r.fp:13.2f} | {r.ev_h:9.2f} | {r.fn10:5.1f}% | "
          f"{r.lat10:16.2f} | {r.p90_10:7.2f} | {r.fn5:4.1f}% | {r.lat5:17.2f} | {r.p90_5:.2f}")

# -----------------------------------------------------------------------------
# 4. Figura: compromisso alarmes/hora x latencia
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogy(df.pers, df.ev_h.clip(lower=1e-2), 'o-', color='tab:blue')
ax[0].set_xlabel('persistencia [s] (0 = instantaneo)')
ax[0].set_ylabel('alarmes falsos por hora')
ax[0].set_title('Alarmes falsos (FP fixo em 5% do tempo)', fontsize=10)
ax[0].grid(True, alpha=0.4, which='both')
ax[1].plot(df.pers, df.lat10, 'o-', color='tab:red', label='X = 10% (mediana)')
ax[1].plot(df.pers, df.p90_10, 'o--', color='tab:red', alpha=0.6, label='X = 10% (p90)')
ax[1].plot(df.pers, df.lat5, 's-', color='tab:orange', label='X = 5% (mediana)')
ax[1].plot(df.pers, df.p90_5, 's--', color='tab:orange', alpha=0.6, label='X = 5% (p90)')
ax[1].axhline(T_MAX, color='k', ls=':', label='T_max = 15 s')
ax[1].set_xlabel('persistencia [s]'); ax[1].set_ylabel('latencia de deteccao [s]')
ax[1].set_title('Latencia de deteccao x persistencia', fontsize=10)
ax[1].legend(fontsize=8); ax[1].grid(True, alpha=0.4)
fig.suptitle(f'Compromisso entre falsos alarmes e latencia (Ts = {TS_MS} ms)', fontsize=11, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(f'compromisso_persistencia_Ts{TS_MS}ms.png', dpi=130, bbox_inches='tight')
print(f"\n[OK] persistencia_Ts{TS_MS}ms.csv e compromisso_persistencia_Ts{TS_MS}ms.png salvos.")
