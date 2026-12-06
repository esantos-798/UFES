"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 13: CUSUM unilateral sobre a inovacao normalizada, comparado com o NIS
==============================================================================

MOTIVACAO
    O script 12 mostrou que a estatistica NIS (media movel de nu^2/S) cruza o
    limiar muitas vezes em regime saudavel (cerca de 75 a 135 eventos por hora com
    FP de 5% do tempo). A falha de capacidade, porem, e um DESLOCAMENTO DE MEDIA do
    atraso, e isso aparece na inovacao com sinal (nu), e nao no seu quadrado.

ESTATISTICA
    z[k] = nu[k] / sqrt(S[k])         (inovacao normalizada; ~N(0,1) se o filtro estiver calibrado)
    g[k] = max(0, g[k-1] + z[k] - kref)  (CUSUM unilateral para aumento de media)
    alarme enquanto g[k] > h. Eventos = bordas de subida do alarme.

CALIBRACAO E COMPARACAO
    h e escolhido nas rodadas saudaveis de calibracao para que a fracao de tempo em
    alarme seja 5%, como no script 12. Depois, nas rodadas novas, medimos:
    alarmes falsos por hora, FN em T_max = 15 s e latencia, para X = 10% e 5%.
    A tabela do script 12 (NIS, persistencia instantanea) e reproduzida no fim para
    comparacao direta.

LIMITACAO
    kref = 0,5 e escolha de projeto (metade do deslocamento de media que se quer
    detectar em unidades de desvio). Nao foi otimizado.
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
T_MAX, FP_ALVO = 15.0, 0.05
KREF = 0.5
CAL_SEED, N_CAL, N_TEST = 999, 20, 30
R_SENSOR = 0.01 ** 2
AQUEC = 10.0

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


def inovacao_z(t, u, y, th, s2, u_m, y_m):
    """Inovacao normalizada z = nu/sqrt(S) do Kalman escalar do ARX(1,2,0)."""
    a1, b1, b2 = th
    Phi, Q, R = -a1, s2, R_SENSOR
    yc, uc = y - y_m, u - u_m
    N = len(yc)
    x, P = yc[0], R
    z = np.full(N, np.nan)
    for k in range(1, N - 1):
        xm = Phi * x + b1 * uc[k] + (b2 * uc[k - 1] if k >= 1 else 0.0)
        Pm = Phi * P * Phi + Q
        nu = yc[k + 1] - xm
        S = Pm + R
        K = Pm / S
        x = xm + K * nu
        P = Pm - K * Pm
        z[k + 1] = nu / np.sqrt(S)
    return z


def cusum(z, kref):
    """CUSUM unilateral para aumento de media, sem reset (g > h indica alarme)."""
    g = np.zeros(len(z))
    for k in range(1, len(z)):
        if np.isnan(z[k]):
            g[k] = g[k - 1]
            continue
        g[k] = max(0.0, g[k - 1] + z[k] - kref)
    return g


def eventos(mask):
    return int(np.sum(np.diff(np.r_[0, mask.astype(int)]) == 1))


# -----------------------------------------------------------------------------
# 1. Modelo e calibracao
# -----------------------------------------------------------------------------
t_c, u_c, y_c = rodada(CAL_SEED)
th, s2, u_m, y_m = identificar_arx12(t_c, u_c, y_c)
print(f"Ts = {TS_MS} ms | ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}) | "
      f"sigma^2 = {s2:.3e} | kref = {KREF}")

g_cal = []
for i in range(N_CAL):
    t, u, y = rodada(5000 + i)
    z = inovacao_z(t, u, y, th, s2, u_m, y_m)
    g = cusum(z, KREF)
    g_cal.append(g[(t >= AQUEC)])
g_cal = np.concatenate(g_cal)
h = float(np.quantile(g_cal, 1 - FP_ALVO))
print(f"Limiar h calibrado para 5% do tempo saudavel em alarme: h = {h:.3f}")

# -----------------------------------------------------------------------------
# 2. Testes: FP em tempo, alarmes/hora e falhas (FN e latencia)
# -----------------------------------------------------------------------------
fp_t, ev_h = [], []
for i in range(N_TEST):
    t, u, y = rodada(7000 + i)
    z = inovacao_z(t, u, y, th, s2, u_m, y_m)
    g = cusum(z, KREF)
    m = t >= AQUEC
    al = (g > h)[m]
    fp_t.append(al.mean())
    ev_h.append(eventos(al) / ((T_TOTAL - AQUEC) / 3600.0))
print(f"Teste saudavel ({N_TEST} rodadas novas): FP = {100*np.mean(fp_t):.2f}% do tempo | "
      f"alarmes falsos = {np.mean(ev_h):.2f} por hora")

print("\nFalhas (T_max = 15 s):")
print(" X (queda) | FN em T_max | latencia mediana [s] | p90 [s]")
res_falha = {}
for nome, c in X_LISTA.items():
    lat = []
    for i in range(N_TEST):
        t, u, y = rodada(9000 + i, c_falha=c)
        z = inovacao_z(t, u, y, th, s2, u_m, y_m)
        g = cusum(z, KREF)
        janela = (t >= T_FALHA) & (t <= T_FALHA + T_MAX)
        idx = np.where(janela & (g > h))[0]
        lat.append(t[idx[0]] - T_FALHA if len(idx) else np.nan)
    lat = np.array(lat)
    ok = lat[~np.isnan(lat)]
    fn = 100 * np.mean(np.isnan(lat))
    med = np.median(ok) if len(ok) else np.nan
    p90 = np.quantile(ok, 0.9) if len(ok) else np.nan
    res_falha[nome] = (fn, med, p90)
    print(f" {nome:>9} | {fn:9.1f}% | {med:20.2f} | {p90:.2f}")

# -----------------------------------------------------------------------------
# 3. Comparacao com o NIS instantaneo (script 12, primeira linha da tabela)
# -----------------------------------------------------------------------------
print("\nReferencia (script 12, NIS instantaneo, mesmo FP de 5%): 135 alarmes/h, "
      "latencia mediana 0,22 s (X=10%) e 1,29 s (X=5%).")

pd.DataFrame([dict(estatistica='CUSUM', h=h, kref=KREF, fp_pct=100*np.mean(fp_t),
                   alarmes_h=np.mean(ev_h), fn10=res_falha['10%'][0], lat10=res_falha['10%'][1],
                   p90_10=res_falha['10%'][2], fn5=res_falha['5%'][0],
                   lat5=res_falha['5%'][1], p90_5=res_falha['5%'][2])]
             ).to_csv(f'cusum_Ts{TS_MS}ms.csv', index=False)
print(f"\n[OK] cusum_Ts{TS_MS}ms.csv salvo.")
