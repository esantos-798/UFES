"""
FIGURA 7 (regerada) - Detecao com Kalman calibrado e CUSUM com reset, h = 155.
Modelo: mediana das calibracoes 5000-5019 (protocolo). Rodada com falha de 10%
(9 Gbps) em t = 150 s, semente 9000 (primeira semente de falha do protocolo).
Saida: fig_passo4_kalman_deteccao_cusum_h155.png
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import script1_simulacao_fila as sim

TS, T_TOTAL, T_FALHA, H = 0.02, 300.0, 150.0, 155.0
KREF, R_SENSOR, SEED = 0.5, 0.01 ** 2, 9000

sim.TS = TS; sim.T_TOTAL = T_TOTAL; sim.T_FALHA = T_FALHA; sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0; sim.C_FALHA = 9.0

def rodada(seed, com_falha, dur=T_TOTAL):
    sim.T_TOTAL = dur
    d = sim.simular(seed, com_falha=com_falha)
    sim.T_TOTAL = T_TOTAL
    return d['tempo_s'].values, d['trafego_u'].values, d['atraso_y'].values, d['ref_atraso_sem_ruido'].values

def identificar(t, u, y):
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    P = np.column_stack([-yy[1:-1], uu[2:], uu[1:-1]])
    Y = yy[2:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    return th, np.mean((Y - P @ th) ** 2), u[w].mean(), y[w].mean()

cal = [identificar(*rodada(s, False, 200.0)[:3]) for s in range(5000, 5020)]
th = np.median(np.array([c[0] for c in cal]), axis=0)
s2 = float(np.median([c[1] for c in cal]))
u_m = float(np.median([c[2] for c in cal]))
y_m = float(np.median([c[3] for c in cal]))

t, u, y, yr = rodada(SEED, True)
a1, b1, b2 = th
Phi, Q, R = -a1, s2, R_SENSOR
yc, uc = y - y_m, u - u_m
N = len(yc)
x, P = yc[0], R
xf = np.full(N, np.nan); nu_v = np.full(N, np.nan); S_v = np.full(N, np.nan)
xf[0] = x
for k in range(1, N - 1):
    xm = Phi * x + b1 * uc[k + 1] + b2 * uc[k]        # indexacao corrigida (nk = 0)
    Pm = Phi * P * Phi + Q
    nu = yc[k + 1] - xm
    S = Pm + R
    K = Pm / S
    x = xm + K * nu
    P = Pm - K * Pm
    xf[k + 1] = x; nu_v[k + 1] = nu; S_v[k + 1] = S

# CUSUM com reset apos alarme (mesma definicao do script 14/15/16/19)
g = np.zeros(N); alarme = np.zeros(N, dtype=bool)
gcur = 0.0
for k in range(N):
    if np.isnan(nu_v[k]):
        g[k] = gcur; continue
    gcur = max(0.0, gcur + nu_v[k] / np.sqrt(S_v[k]) - KREF)
    g[k] = gcur
    if gcur > H:
        alarme[k] = True
        gcur = 0.0

primeiro = np.where(alarme & (t >= T_FALHA))[0]
t_al = t[primeiro[0]] if len(primeiro) else np.nan
print(f"Modelo: a1={th[0]:.4f} b=({th[1]:.4f},{th[2]:.4f}) sigma2={s2:.3e}")
print(f"Primeiro alarme apos a falha: t = {t_al:.2f} s (latencia = {t_al - T_FALHA:.2f} s)")
print(f"Alarmes antes da falha (t < 150 s): {int(np.sum(alarme & (t < T_FALHA)))}")

fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7.5))
sel = (t >= 135) & (t <= 175)
a.plot(t[sel], yr[sel], 'b', lw=1.3, label='y real (referencia)')
a.plot(t[sel], y[sel], 'g:', lw=0.9, label='y medido')
a.plot(t[sel], xf[sel] + y_m, 'r', lw=1.2, label='y filtrado (Kalman)')
a.axvline(T_FALHA, color='k', ls='--', lw=1.2)
a.set_title('Zoom em torno da falha (135-175 s): y real vs medido vs filtrado')
a.set_xlabel('Tempo (s)'); a.set_ylabel('Atraso (ms)'); a.grid(True); a.legend(loc='best')
b.plot(t, g, 'r', lw=1.1)
b.axhline(H, color='k', ls='--', lw=1.2, label=f'Limiar h = {H:.0f}')
b.axvline(T_FALHA, color='b', ls='--', lw=1.2, label='Falha t = 150 s')
if not np.isnan(t_al):
    b.axvline(t_al, color='m', ls=':', lw=1.2, label=f'Alarme t = {t_al:.2f} s')
b.set_title('Detector CUSUM com reset sobre a inovacao do Filtro de Kalman')
b.set_xlabel('Tempo (s)'); b.set_ylabel('Estatistica g_k'); b.grid(True); b.legend(loc='best')
plt.tight_layout()
plt.savefig('fig_passo4_kalman_deteccao_cusum_h155.png', dpi=130)
print('[OK] fig_passo4_kalman_deteccao_cusum_h155.png salvo')