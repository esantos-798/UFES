"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
Tema: Predicao de Atraso e Deteccao de Falhas em Redes 5G/OTN

SCRIPT 3 de 3: Filtro de Kalman + Previsao + Deteccao de Falhas
==============================================================================

ENTRADAS (geradas pelos Scripts 1 e 2)
    dados_rls.csv       serie com falha + parametros do RLS
    modelo_arx.json     modelo ARX congelado (ajustado no periodo saudavel)
    dados_saudavel.csv  rodada SEM falha, outra semente (mede falso alarme)

TRES PARTES
    1. FILTRO DE KALMAN COMO ESTIMADOR DE PARAMETROS
       O modelo ARX e y[k] = phi[k]' theta + e[k]. Tratamos theta como estado
       que evolui como passeio aleatorio:
            theta[k] = theta[k-1] + w[k],   w ~ N(0, Q)     (Q = q * I)
            y[k]     = phi[k]' theta[k] + v[k],  v ~ N(0, R)   (R = var. do residuo)
       Predicao:   P- = P + Q
       Inovacao:   r = y - phi' theta ;   S = phi' P- phi + R
       Ganho:      K = P- phi / S
       Correcao:   theta += K r ;   P = P- - K phi' P-
       Este e o filtro de Kalman do problema de identificacao; o RLS com
       esquecimento e um caso particular (lambda <-> Q).

    2. PREVISAO h PASSOS A FRENTE (modelo congelado)
       Recursao do ARX em malha aberta, com entrada futura mantida igual a
       u[k] (carga lenta). Variancia do erro: sigma^2 * soma(psi_i^2), psi =
       resposta ao impulso de 1/A(q). Da P(y[k+h] > SLA).
       Avaliacao por RMSE contra baselines (persistencia e media).

    3. DETECCAO DE FALHAS PELA INOVACAO
       Residuo do modelo CONGELADO, normalizado:  nu[k] = r[k]^2 / sigma^2.
       Estatistica: media de nu em janela de W amostras (NIS em janela).
       Se o residuo fosse gaussiano e branco, W*media ~ qui-quadrado(W). Aqui
       o residuo tem caudas pesadas (rajadas de fila), entao o limiar teorico
       gera falsos alarmes; usamos um LIMIAR EMPIRICO calibrado no periodo
       saudavel conhecido (t <= T_VAL) e testado numa rodada saudavel
       independente.
       Diferente da variancia em janela (versao antiga), esta estatistica
       tambem reage a MUDANCA DE MEDIA do residuo.
       Avaliacao: latencia de deteccao e falsos alarmes em rodada saudavel.

NADA aqui usa a estrutura interna da planta: so u, y e o modelo identificado.
==============================================================================
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURACAO
# =============================================================================
T_FALHA   = 150.0     # so para medir latencia e marcar graficos
SLA_MS    = 1.0       # limite URLLC [ms]
Q_KALMAN  = 1e-5      # variancia do passeio aleatorio de cada parametro
P0_KALMAN = 1e-2      # incerteza inicial dos parametros
JANELA_S  = 5.0       # janela do detector [s]
FATOR_LIMIAR = 1.2    # limiar empirico = FATOR x maximo da estatistica no periodo saudavel
ALFA      = 1e-3      # so para comparar com o limiar teorico chi2 (nao e usado)
HORIZONTES = [1, 5, 10, 20]      # em amostras (x Ts)
H_PLOT    = 10

# =============================================================================
# FUNCOES
# =============================================================================
def regressor(yc, uc, k, na, nb, nk):
    return np.array([yc[k - i] for i in range(1, na + 1)] +
                    [uc[k - nk - j] for j in range(nb)])


def residuo_congelado(y_raw, u_raw, m):
    na, nb, nk = m['na'], m['nb'], m['nk']
    th = np.array(m['theta'])
    yc, uc = y_raw - m['y_media'], u_raw - m['u_media']
    k0 = max(na, nb + nk - 1)
    r = np.full(len(yc), np.nan)
    for k in range(k0, len(yc)):
        r[k] = yc[k] - regressor(yc, uc, k, na, nb, nk) @ th
    return r


def nis_janela(r, sigma2, W):
    nu = r**2 / sigma2
    s = pd.Series(nu).rolling(W, min_periods=W).mean().values
    return s


def previsao(y_raw, u_raw, m, h):
    """Previsao h passos a frente (ARX congelado, u futuro = u[k])."""
    na, nb, nk = m['na'], m['nb'], m['nk']
    th = np.array(m['theta'])
    yc, uc = y_raw - m['y_media'], u_raw - m['u_media']
    N = len(yc)
    k0 = max(na, nb + nk - 1)
    pred = np.full(N, np.nan)             # pred[k+h] feita no instante k
    for k in range(k0, N - h):
        yy = list(yc[k - na + 1:k + 1]) if na > 0 else []
        uu = lambda idx: uc[min(idx, k)]  # entrada futura mantida = u[k]
        for s in range(1, h + 1):
            kk = k + s
            v = sum(th[i - 1] * (yy[-i] if i <= len(yy) else 0.0)
                    for i in range(1, na + 1))
            v += sum(th[na + j] * uu(kk - nk - j) for j in range(nb))
            yy.append(v)
        pred[k + h] = yy[-1] + m['y_media']
    return pred


def var_erro_h(m, h):
    """Variancia do erro de previsao h passos: sigma^2 * sum psi_i^2."""
    na = m['na']
    a = np.array(m['theta'][:na])
    psi = [1.0]
    for i in range(1, h):
        v = sum(a[j] * psi[i - 1 - j] for j in range(na) if i - 1 - j >= 0)
        psi.append(v)
    return m['sigma2_residuo'] * np.sum(np.square(psi))


def rmse(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok])**2)))

# =============================================================================
# 0. CARGA
# =============================================================================
m = json.load(open('modelo_arx.json'))
df = pd.read_csv('dados_rls.csv')
dfs = pd.read_csv('dados_saudavel.csv')
t = df['tempo_s'].values
y, u = df['atraso_y'].values, df['trafego_u'].values
ys, us = dfs['atraso_y'].values, dfs['trafego_u'].values
N, TS = len(t), m['TS']
na, nb, nk = m['na'], m['nb'], m['nk']
th0 = np.array(m['theta'])
sigma2 = m['sigma2_residuo']
nomes = [f"a{i}" for i in range(1, na + 1)] + [f"b{j+1}" for j in range(nb)]
i_val = (t > m['T_EST']) & (t <= m['T_VAL'])

print(f"Modelo congelado: ARX({na},{nb},{nk}) | theta = "
      f"{np.array2string(th0, precision=4)} | sigma^2 = {sigma2:.3e} ms^2")

# =============================================================================
# 1. KALMAN: RASTREIO DE PARAMETROS
# =============================================================================
p = na + nb
k0 = max(na, nb + nk - 1)
yc, uc = y - m['y_media'], u - m['u_media']
theta = th0.copy()
P = P0_KALMAN * np.eye(p)
Q = Q_KALMAN * np.eye(p)
R = sigma2
th_kal = np.full((N, p), np.nan)
nis_kal = np.full(N, np.nan)
for k in range(k0, N):
    P_ = P + Q
    phi = regressor(yc, uc, k, na, nb, nk)
    r = yc[k] - phi @ theta
    S = phi @ P_ @ phi + R
    K = P_ @ phi / S
    theta = theta + K * r
    P = P_ - np.outer(K, phi @ P_)
    th_kal[k] = theta
    nis_kal[k] = r**2 / S

print(f"\nKalman (q = {Q_KALMAN:g}): theta medio saudavel = "
      f"{np.array2string(np.nanmean(th_kal[i_val], axis=0), precision=4)} | "
      f"pos-falha = {np.array2string(np.nanmean(th_kal[t > T_FALHA], axis=0), precision=4)}")

# =============================================================================
# 2. PREVISAO
# =============================================================================
print("\nPrevisao (janela saudavel de validacao) - RMSE [ms]:")
print("  h(amostras) h(s)  | modelo ARX | persistencia y[k] | media | desvio previsto")
r_now = residuo_congelado(y, u, m)
print(f"  {'0 (u[k] conhecido)':>18} | {rmse(r_now[i_val], np.zeros(N)[i_val]):9.4f}  | "
      f"{'-':>15}   | {rmse(np.full(N, m['y_media'])[i_val], y[i_val]):.4f} | "
      f"{np.sqrt(sigma2):.4f}")
prev = {}
for h in HORIZONTES:
    pr = previsao(y, u, m, h)
    prev[h] = pr
    alvo = y.copy()
    pers = np.full(N, np.nan); pers[h:] = y[:-h]
    media = np.full(N, m['y_media'])
    sel = i_val
    print(f"  {h:6d}   {h*TS:5.1f} | {rmse(pr[sel], alvo[sel]):9.4f}  | "
          f"{rmse(pers[sel], alvo[sel]):15.4f}   | {rmse(media[sel], alvo[sel]):.4f} | "
          f"{np.sqrt(var_erro_h(m, h)):.4f}")

# P(y[k+h] > SLA) no horizonte de plotagem
sd_h = np.sqrt(var_erro_h(m, H_PLOT))
p_sla = 1 - norm.cdf((SLA_MS - prev[H_PLOT]) / sd_h)

# =============================================================================
# 3. DETECCAO
# =============================================================================
W = int(round(JANELA_S / TS))
thr_teo = chi2.ppf(1 - ALFA, W) / W
stat = nis_janela(residuo_congelado(y, u, m), sigma2, W)
stat_s = nis_janela(residuo_congelado(ys, us, m), sigma2, W)

# limiar empirico: periodo saudavel conhecido (t <= T_VAL), sem usar a falha
ref = (t <= m['T_VAL']) & ~np.isnan(stat)
thr = FATOR_LIMIAR * np.nanmax(stat[ref])

def n_eventos(alarme):
    return int(np.sum(np.diff(np.concatenate([[0], alarme.astype(int)])) == 1))

pre = (t <= T_FALHA) & ~np.isnan(stat)
fa_pre = n_eventos(stat[pre] > thr)
fa_sau = n_eventos(stat_s[~np.isnan(stat_s)] > thr)
fa_teo = n_eventos(stat_s[~np.isnan(stat_s)] > thr_teo)
idx = np.where((stat > thr) & (t > T_FALHA))[0]
idx_al = None if len(idx) == 0 else idx[0]

print(f"\nDeteccao: janela = {W} amostras ({JANELA_S:.1f} s) | "
      f"limiar empirico = {thr:.2f} | limiar teorico chi2 = {thr_teo:.2f}")
print(f"Falso alarme (limiar empirico): {fa_pre} eventos antes da falha | "
      f"{fa_sau} eventos na rodada saudavel independente (300 s)")
print(f"Para comparar, com o limiar teorico chi2: {fa_teo} eventos na rodada saudavel")
lat = None
if idx_al is not None:
    lat = t[idx_al] - T_FALHA
    print(f"Falha em t = {T_FALHA:.1f} s | alarme em t = {t[idx_al]:.1f} s | "
          f"latencia = {lat:.1f} s")
else:
    print("Nenhum alarme apos a falha (ajuste FATOR_LIMIAR / JANELA_S).")
frac_pre = float(np.mean(y[t <= T_FALHA] > SLA_MS))
frac_pos = float(np.mean(y[t > T_FALHA] > SLA_MS))
print(f"Amostras com y > {SLA_MS} ms: antes da falha = {100*frac_pre:.2f}% | "
      f"depois = {100*frac_pos:.2f}%  (a falha eleva a media, mas o SLA e "
      f"violado esporadicamente)")

# salvar resultados
pd.DataFrame({'tempo_s': t, 'y': y, 'stat_nis_janela': stat,
              'alarme': (stat > thr).astype(int),
              **{f'{n}_kalman': th_kal[:, i] for i, n in enumerate(nomes)},
              f'prev_h{H_PLOT}': prev[H_PLOT], f'p_sla_h{H_PLOT}': p_sla}
             ).to_csv('dados_deteccao.csv', index=False)

# =============================================================================
# GRAFICOS
# =============================================================================
fig, ax = plt.subplots(4, 1, figsize=(13, 15))
fig.suptitle('Script 3: Kalman, Previsao e Deteccao de Falhas - Rede 5G/OTN',
             fontsize=13, fontweight='bold')
z = (t > T_FALHA - 30) & (t <= T_FALHA + 50)

# 1) previsao h=H_PLOT
a = ax[0]
a.plot(t[z], y[z], color='steelblue', lw=0.7, label='y medido')
a.plot(t[z], prev[H_PLOT][z], color='darkorange', lw=1.0,
       label=f'Previsao {H_PLOT*TS:.1f} s a frente (modelo congelado)')
a.fill_between(t[z], prev[H_PLOT][z] - 2 * sd_h, prev[H_PLOT][z] + 2 * sd_h,
               color='darkorange', alpha=0.2, label='+/- 2 desvios previstos')
a.axhline(SLA_MS, color='red', ls='--', lw=1.2, label='SLA = 1 ms')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5, label='Falha')
a.set_title('Previsao com intervalo (o modelo saudavel nao antecipa a falha: '
            'a perda de capacidade e exogena)')
a.set_ylabel('Atraso [ms]'); a.set_xlabel('Tempo [s]')
a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4)

# 2) parametros: RLS vs Kalman
a = ax[1]
cmap = ['purple', 'teal', 'darkorange', 'green']
for i, n_ in enumerate(nomes):
    a.plot(t, df[f'{n_}_rls'], color=cmap[i % 4], lw=0.7, alpha=0.6,
           label=f'{n_} RLS (lambda = {m["LAMBDA_REF"]})')
    a.plot(t, th_kal[:, i], color=cmap[i % 4], lw=1.6, ls='--',
           label=f'{n_} Kalman (q = {Q_KALMAN:g})')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5)
a.set_title('Parametros: RLS com esquecimento x Kalman (passeio aleatorio)')
a.set_xlabel('Tempo [s]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4)

# 3) detector
a = ax[2]
a.semilogy(t, stat, color='purple', lw=1.0, label='NIS em janela (rodada com falha)')
a.semilogy(dfs['tempo_s'], stat_s, color='gray', lw=0.8, alpha=0.8,
           label='NIS em janela (rodada saudavel)')
a.axhline(thr, color='red', ls='--', lw=1.3, label=f'Limiar empirico = {thr:.1f}')
a.axhline(thr_teo, color='orange', ls=':', lw=1.2, label=f'Limiar teorico chi2 = {thr_teo:.2f} (nao adequado)')
a.axhline(1.0, color='green', ls='--', lw=1.0, label='Valor esperado saudavel = 1')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5, label='Falha real')
if idx_al is not None:
    a.axvline(t[idx_al], color='darkred', ls='-.', lw=1.3,
              label=f'Alarme em t = {t[idx_al]:.1f} s (+{lat:.1f} s)')
a.set_title('Estatistica do detector: media em janela de r^2/sigma^2 '
            '(inovacao do modelo congelado)')
a.set_xlabel('Tempo [s]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4, which='both')

# 4) RMSE por horizonte
a = ax[3]
hs = np.arange(len(HORIZONTES))
r_mod = [rmse(prev[h][i_val], y[i_val]) for h in HORIZONTES]
r_per = []
for h in HORIZONTES:
    pers = np.full(N, np.nan); pers[h:] = y[:-h]
    r_per.append(rmse(pers[i_val], y[i_val]))
r_med = [rmse(np.full(N, m['y_media'])[i_val], y[i_val])] * len(HORIZONTES)
a.bar(hs - 0.25, r_mod, 0.25, label='ARX congelado', color='darkorange')
a.bar(hs, r_per, 0.25, label='Persistencia y[k]', color='steelblue')
a.bar(hs + 0.25, r_med, 0.25, label='Media saudavel', color='gray')
a.set_xticks(hs); a.set_xticklabels([f'{h} ({h*TS:.1f} s)' for h in HORIZONTES])
a.set_xlabel('Horizonte h (amostras)'); a.set_ylabel('RMSE [ms]')
a.set_title('RMSE da previsao por horizonte (janela saudavel de validacao)')
a.legend(fontsize=8); a.grid(True, alpha=0.4, axis='y')

plt.tight_layout()
plt.savefig('grafico_kalman_deteccao.png', dpi=150, bbox_inches='tight')
print("[OK] Grafico salvo em 'grafico_kalman_deteccao.png' e 'dados_deteccao.csv'")
