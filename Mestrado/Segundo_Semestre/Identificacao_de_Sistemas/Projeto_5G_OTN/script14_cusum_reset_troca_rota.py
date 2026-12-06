"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 14: (1) CUSUM com reset, comparado com o NIS por curva alarmes/hora x latencia
           (2) Teste de troca de rota: degrau de latencia conhecido (APS)
==============================================================================

(1) COMPARACAO JUSTA
    No script 13 o CUSUM nao zerava apos o alarme e gerava ~1300 eventos/h.
    Aqui, o CUSUM zera g apos cada alarme (CUSUM padrao). Os dois detectores
    (NIS instantaneo e CUSUM com reset) sao comparados pela mesma curva:
    eventos de alarme falso por hora em regime saudavel x latencia de deteccao
    das falhas X = 10% e X = 5%, varrendo o limiar.

(2) TROCA DE ROTA (APS)
    Um chaveamento 1+1 ou restauracao troca o caminho e cria um degrau de
    latencia Delta = (L_prot - L_work) * 4,9 us/km (SMF). O evento APS e
    reportado pelo equipamento. Testamos:
      - sem tratamento: degrau Delta em t = 100 s; quantos alarmes falsos?
      - com tratamento: o degrau esperado (das distancias) e subtraido de y
        apos o evento APS; quantos alarmes falsos restam?
    Deltas testados: 10 us (2 km de diferenca) e 100 us.

LIMITACOES
    - O modelo ARX(1,2,0) e identificado em uma semente saudavel de calibracao.
    - O tratamento do APS usa o Delta exato (conhecido por construcao). Na pratica,
      o Delta vem das distancias do plano de rota, com incerteza.
    - Medicao com ruido de 10 us (1 sigma): deltas abaixo disso so sao vistos
      depois de media ao longo do tempo.
==============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import script1_simulacao_fila as sim

TS = 0.02
T_TOTAL, T_FALHA = 200.0, 100.0
X_LISTA = {"10%": 9.0, "5%": 9.5}
T_MAX = 15.0
KREF = 0.5
CAL_SEED, N_CAL, N_TEST = 999, 40, 120
R_SENSOR = 0.01 ** 2
AQUEC = 10.0
W = int(round(5.0 / TS))
DELTAS_MS = {"10 us": 0.010, "100 us": 0.100}
US_KM = 4.9e-3                     # ms por km (4,9 us/km, SMF)
LQ = 0.7                           # horas de dados para a curva (normalizacao)

sim.TS = TS
sim.T_TOTAL = T_TOTAL
sim.T_FALHA = T_FALHA
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0


def rodada(seed, c_falha=None, degrau_ms=None):
    sim.C_FALHA = c_falha if c_falha is not None else 10.0
    d = sim.simular(seed, com_falha=c_falha is not None)
    t = d['tempo_s'].values
    y = d['atraso_y'].values.copy()
    u = d['trafego_u'].values
    if degrau_ms is not None:
        y[t >= T_FALHA] += degrau_ms
    return t, u, y


def identificar(t, u, y):
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    P = np.column_stack([-yy[1:-1], uu[2:], uu[1:-1]])
    Y = yy[2:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    return th, np.mean((Y - P @ th) ** 2), u[w].mean(), y[w].mean()


def kalman_inov(t, u, y, th, s2, u_m, y_m, y_offset=None):
    """Retorna inovacao nu e covariancia S do Kalman escalar do ARX(1,2,0)."""
    a1, b1, b2 = th
    Phi, Q, R = -a1, s2, R_SENSOR
    yc = y - y_m
    uc = u - u_m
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


def nis_stat(nu, S):
    return pd.Series(nu ** 2 / S).rolling(W, min_periods=W).mean().values


def cusum_reset(z, h):
    """CUSUM unilateral com reset apos alarme. Retorna mascara de alarmes (um por evento)."""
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


def eventos(mask):
    return int(np.sum(np.diff(np.r_[0, mask.astype(int)]) == 1))


# -----------------------------------------------------------------------------
# 1. Modelo e calibracao
# -----------------------------------------------------------------------------
# protocolo: mediana de 20 calibracoes (sementes 5000-5019)
_cal = [identificar(*rodada(sem)) for sem in range(5000, 5020)]
th = np.median(np.array([c[0] for c in _cal]), axis=0)
s2 = float(np.median([c[1] for c in _cal]))
u_m = float(np.median([c[2] for c in _cal]))
y_m = float(np.median([c[3] for c in _cal]))
print(f"ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), sigma^2 = {s2:.3e}")

nu_cal, S_cal = [], []
for i in range(N_CAL):
    t, u, y = rodada(5000 + i)
    nu, S = kalman_inov(t, u, y, th, s2, u_m, y_m)
    m = t >= AQUEC
    nu_cal.append((nu, S, m))

z_cal = np.concatenate([(nu / np.sqrt(S))[m] for nu, S, m in nu_cal])
nis_cal = np.concatenate([nis_stat(nu, S)[m] for nu, S, m in nu_cal])
cus_cal_grid = {}  # calcula CUSUM por limiar depois (sem reset o g depende do h)

# -----------------------------------------------------------------------------
# 2. Curva alarmes/hora x latencia: NIS instantaneo e CUSUM com reset
# -----------------------------------------------------------------------------
QUANTIS = [0.90, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
thr_nis = [np.quantile(nis_cal[~np.isnan(nis_cal)], q) for q in QUANTIS]

# limiares do CUSUM: quantis da estatistica g sobre a calibracao (com reset para cada h)
def cusum_saude(nu_list, h):
    ev, tot = 0, 0.0
    for nu, S, m in nu_list:
        z = nu / np.sqrt(S)
        al = cusum_reset(z, h)[m]
        ev += eventos(al)
        tot += len(al) * TS
    return ev / (tot / 3600.0)

h_grid = np.quantile(z_cal[~np.isnan(z_cal)], [0.5, 0.9, 0.99])  # ponto de partida para escala
h_grid = [8.0, 15.0, 25.0, 40.0, 60.0, 90.0, 130.0, 200.0]

def avaliar_falha(detector, par):
    out = {}
    for nome, c in X_LISTA.items():
        lat = []
        for i in range(N_TEST):
            t, u, y = rodada(9000 + i, c_falha=c)
            nu, S = kalman_inov(t, u, y, th, s2, u_m, y_m)
            if detector == 'NIS':
                st = nis_stat(nu, S)
                janela = (t >= T_FALHA) & (t <= T_FALHA + T_MAX) & ~np.isnan(st)
                idx = np.where(janela & (st > par))[0]
            else:
                al = cusum_reset(nu / np.sqrt(S), par)
                janela = (t >= T_FALHA) & (t <= T_FALHA + T_MAX)
                idx = np.where(janela & al)[0]
            lat.append(t[idx[0]] - T_FALHA if len(idx) else np.nan)
        lat = np.array(lat)
        ok = lat[~np.isnan(lat)]
        out[nome] = (100 * np.mean(np.isnan(lat)),
                     np.median(ok) if len(ok) else np.nan,
                     np.quantile(ok, 0.9) if len(ok) else np.nan)
    return out

def alarmes_saude(detector, par):
    ev, tot = 0, 0.0
    for i in range(N_TEST):
        t, u, y = rodada(7000 + i)
        nu, S = kalman_inov(t, u, y, th, s2, u_m, y_m)
        m = t >= AQUEC
        if detector == 'NIS':
            al = (nis_stat(nu, S) > par)[m]
        else:
            al = cusum_reset(nu / np.sqrt(S), par)[m]
        ev += eventos(al)
        tot += len(al) * TS
    return ev / (tot / 3600.0)

linhas = []
for q, thr in zip(QUANTIS, thr_nis):
    ah = alarmes_saude('NIS', thr)
    fl = avaliar_falha('NIS', thr)
    linhas.append(dict(detector='NIS', parametro=round(float(thr), 3), alarmes_h=ah,
                       fn10=fl['10%'][0], lat10=fl['10%'][1], fn5=fl['5%'][0], lat5=fl['5%'][1]))
for h in h_grid:
    ah = alarmes_saude('CUSUM', h)
    fl = avaliar_falha('CUSUM', h)
    linhas.append(dict(detector='CUSUM', parametro=h, alarmes_h=ah,
                       fn10=fl['10%'][0], lat10=fl['10%'][1], fn5=fl['5%'][0], lat5=fl['5%'][1]))
df = pd.DataFrame(linhas)
df.to_csv('curva_alarmes_latencia_reset.csv', index=False)
print("\nCurva alarmes falsos/h x latencia (regime saudavel de teste, falhas de X = 10% e 5%):")
print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# -----------------------------------------------------------------------------
# 3. Troca de rota: degrau de latencia com e sem tratamento do APS
# -----------------------------------------------------------------------------
# h escolhido para ~10 alarmes/h em regime saudavel (ponto de operacao assumido)
cand = df[df.detector == 'CUSUM'].copy()
h_op = float(cand.iloc[(cand.alarmes_h - 10).abs().argmin()].parametro)
print(f"\nPonto de operacao CUSUM assumido (~10 alarmes/h saudavel): h = {h_op}")

print("\nTroca de rota (degrau em t = 100 s, 30 rodadas por caso): alarmes falsos apos o APS")
print(" degrau      | sem tratamento (eventos/rodada) | com tratamento APS (eventos/rodada)")
for nome, dm in DELTAS_MS.items():
    sem, com = [], []
    for i in range(N_TEST):
        t, u, y = rodada(7000 + i, degrau_ms=dm)
        nu, S = kalman_inov(t, u, y, th, s2, u_m, y_m)
        al = cusum_reset(nu / np.sqrt(S), h_op)
        sem.append(eventos(al[t >= T_FALHA]))
        t2, u2, y2 = rodada(7000 + i, degrau_ms=dm)
        y2 = y2.copy()
        y2[t2 >= T_FALHA] -= dm          # APS reconhecido, degrau esperado subtraido
        nu2, S2 = kalman_inov(t2, u2, y2, th, s2, u_m, y_m)
        al2 = cusum_reset(nu2 / np.sqrt(S2), h_op)
        com.append(eventos(al2[t2 >= T_FALHA]))
    print(f" {nome:<10} | {np.mean(sem):31.2f} | {np.mean(com):33.2f}")

print("\nDelta esperado para 10 km -> 12 km (SMF, 4,9 us/km): "
      f"{2 * 4.9:.1f} us; para o caso de 100 us, equivale a ~20 km de diferenca.")
print("[OK] curva_alarmes_latencia_reset.csv salvo.")