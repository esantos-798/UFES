"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
Tema: Predicao de Atraso e Deteccao de Falhas em Redes 5G/OTN

SCRIPT 3 de 3: Filtro de Kalman + Previsao + Deteccao de Falhas
==============================================================================

ALINHAMENTO COM O MATERIAL DA DISCIPLINA
    Este script segue o material "Filtro de Kalman" (Profs. Salles e Fardin)
    e os exemplos exemplo1a/1b/1c.m. Notacao dos slides:

        x[k+1] = Phi x[k] + Gamma u[k] + T w[k]      w ~ N(0,Q)     (eq. 1)
        y[k+1] = H x[k+1] + v[k+1]                   v ~ N(0,R)

        Inicializacao:  R, Q, P0+, x0+  e k = 0
        Previsao 1 passo a frente (eq. 10.b, 10.c):
            x-[k+1] = Phi x+[k] + Gamma u[k]
            P-[k+1] = Phi P+[k] Phi' + T Q T'
        Atualizacao (eq. 11, 12, 15):
            K[k+1]  = P-[k+1] H' [H P-[k+1] H' + R]^-1
            x+[k+1] = x-[k+1] + K[k+1] (y[k+1] - H x-[k+1])
            P+[k+1] = P-[k+1] - K[k+1] H P-[k+1]
        Inovacao (eq. 10.a):  ytil-[k+1] = y[k+1] - H x-[k+1]
        Covariancia da inovacao (eq. 8):  S = H P- H' + R

    Tipos de problema (slide 5): previsao (k < t), filtragem (k = t) e
    suavizacao (k > t). Aqui usamos PREVISAO e FILTRAGEM.

    Correspondencia com os exemplos .m:  A -> Phi, B -> Gamma, T -> T, C -> H,
    xo -> x+, xp -> x-, Mn -> K, yr/ym/yo -> y real / medido / filtrado,
    errcov = C P+ C'.

TRES PARTES
    A. FILTRO DE KALMAN DE ESTADO (como no exemplo1a/1c.m)
       O modelo ARX identificado no Script 2 e escrito em espaco de estados.
       O estado e o atraso (e suas defasagens); a entrada conhecida e o
       trafego; y e o atraso medido. Compara-se y real x filtrado x medido
       e discute-se a escolha de Q e R (confio no modelo ou na medida).
       Previsao h passos = so a etapa de previsao (sem atualizacao).
    B. FILTRO DE KALMAN COMO IDENTIFICADOR RECURSIVO DE PARAMETROS
       Observacao (ii) do material: equivalencia entre o filtro de Kalman e a
       identificacao recursiva (Aguirre, caps. 8 e 9). Estado = theta
       (Phi = I, T = I, H[k] = phi[k]'); compara-se com o RLS do Script 2.
    C. DETECCAO DE FALHAS PELA INOVACAO
       Estatistica: media em janela de ytil^2 / S (inovacao normalizada).
       Limiar empirico (o residuo tem caudas pesadas), testado numa rodada
       saudavel independente.

NOTA SOBRE O LIMIAR DO DETECTOR
    O limiar empirico (1,2 x maximo da estatistica no periodo saudavel) e
    definido por um unico evento (aumento de trafego perto de t = 22 s).
    A rodada saudavel independente tem maximo bem menor, o que sustenta a
    ausencia de falso alarme, mas a margem e limitada; avaliar com varias
    sementes (Monte Carlo) e o proximo passo para consolidar o limiar.

ENTRADAS: dados_rls.csv, modelo_arx.json, dados_saudavel.csv e
          dados_simulacao.csv (esta so para a coluna 'ref_atraso_sem_ruido',
          usada APENAS para avaliar o filtro, como o 'y real' do exemplo .m;
          nunca entra nos modelos).
==============================================================================
"""

import json
import sys, os
TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get('TS_MS', 100))   # periodo de polling [ms]
SUF = f'_Ts{TS_MS}ms'     # sufixo dos arquivos do cenario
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
R_MEDICAO = 0.01**2   # variancia do ruido de medicao do atraso [ms^2]
                      # (precisao do instrumento/gerencia, assumida conhecida)
Q_ESTADO_FATOR = 1.0  # Q = fator * variancia do residuo do ARX (erro de equacao)
Q_PARAM   = 1e-5      # variancia do passeio aleatorio de cada parametro (Parte B)
P0_PARAM  = 1e-2      # incerteza inicial dos parametros (Parte B)
JANELA_S  = 5.0       # janela do detector [s]
FATOR_LIMIAR = 1.2    # limiar = FATOR x maximo da estatistica no periodo saudavel
HORIZONTES = [1, 5, 10, 20]      # em amostras (x Ts)
H_PLOT    = 10

# =============================================================================
# FUNCOES
# =============================================================================
def modelo_espaco_estados(m):
    """ARX(na,nb,nk) -> (Phi, e1) com x[k] = [yc[k], ..., yc[k-na+1]]'.
       Gamma*u[k] corresponde a d[k] = sum_j b_j * uc[k-nk-j] (entrada conhecida)."""
    na = m['na']
    a = np.array(m['theta'][:na])
    Phi = np.zeros((na, na))
    Phi[0, :] = -a                             # convencao A(q) = 1 + a1 q^-1 + ...
    if na > 1:
        Phi[1:, :-1] = np.eye(na - 1)
    e1 = np.zeros((na, 1)); e1[0, 0] = 1.0
    return Phi, e1


def entrada_conhecida(uc, k, m, k_ref=None):
    """d[k] = sum_j b_j uc[k-nk-j]; se k_ref, entradas futuras ficam congeladas em uc[k_ref]."""
    nb, nk = m['nb'], m['nk']
    b = m['theta'][m['na']:]
    lim = k if k_ref is None else k_ref
    return sum(b[j] * uc[min(k - nk - j, lim)] for j in range(nb))


def kalman_estado(y, u, m, Q, R):
    """Parte A: filtro de Kalman de estado (eqs. 10.b, 10.c, 11, 12, 15)."""
    na, nb, nk = m['na'], m['nb'], m['nk']
    Phi, e1 = modelo_espaco_estados(m)
    H = e1.T                                   # H = [1 0 ... 0]
    Tm = e1                                    # T = [1 0 ... 0]'
    yc, uc = y - m['y_media'], u - m['u_media']
    N = len(yc)
    k0 = max(na, nb + nk - 1)
    # Inicializacao: x0+ = ultimas medidas; P0+ = R (estado conhecido ~ medida)
    xp = np.array([[yc[k0 - 1 - i]] for i in range(na)])
    Pp = R * np.eye(na)
    xmais = np.full(N, np.nan); xmenos = np.full(N, np.nan)
    Pmais = np.full(N, np.nan); Pmenos = np.full(N, np.nan)
    inov = np.full(N, np.nan); S_ = np.full(N, np.nan); Kg = np.full(N, np.nan)
    X_all = np.full((N, na), np.nan); P_all = np.zeros((N, na, na))
    for k in range(k0, N):
        d = entrada_conhecida(uc, k, m)
        # --- Previsao 1 passo a frente
        xm = Phi @ xp + e1 * d                 # x-  = Phi x+ + Gamma u
        Pm = Phi @ Pp @ Phi.T + Tm * Q @ Tm.T  # P-  = Phi P+ Phi' + T Q T'
        # --- Atualizacao
        S = (H @ Pm @ H.T)[0, 0] + R           # S = H P- H' + R
        K = (Pm @ H.T) / S                     # K = P- H' S^-1
        nu = yc[k] - (H @ xm)[0, 0]            # inovacao ytil-
        xp = xm + K * nu                       # x+ = x- + K ytil-
        Pp = Pm - K @ H @ Pm                   # P+ = P- - K H P-
        xmais[k], xmenos[k] = xp[0, 0], xm[0, 0]
        Pmais[k], Pmenos[k] = Pp[0, 0], Pm[0, 0]
        inov[k], S_[k], Kg[k] = nu, S, K[0, 0]
        X_all[k] = xp[:, 0]; P_all[k] = Pp
    return dict(xmais=xmais + m['y_media'], xmenos=xmenos + m['y_media'],
                Pmais=Pmais, Pmenos=Pmenos, inov=inov, S=S_, K=Kg,
                X=X_all, P=P_all, Phi=Phi, e1=e1, k0=k0)


def previsao_h(kf, y, u, m, Q, R, h):
    """Previsao h passos (k < t): so a etapa de previsao, sem atualizacao.
       Entrada futura mantida igual a u[k] (carga lenta)."""
    Phi, e1 = kf['Phi'], kf['e1']
    uc = u - m['u_media']
    N = len(y)
    pred = np.full(N, np.nan); var = np.full(N, np.nan)
    for k in range(kf['k0'], N - h):
        x = kf['X'][k].reshape(-1, 1); P = kf['P'][k].copy()
        for s in range(1, h + 1):
            d = entrada_conhecida(uc, k + s, m, k_ref=k)
            x = Phi @ x + e1 * d
            P = Phi @ P @ Phi.T + e1 * Q @ e1.T
        pred[k + h] = x[0, 0] + m['y_media']
        var[k + h] = P[0, 0] + R
    return pred, var


def kalman_parametros(y, u, m, q, p0):
    """Parte B: x = theta (Phi = I, T = I, H[k] = phi[k]')."""
    na, nb, nk = m['na'], m['nb'], m['nk']
    p = na + nb
    k0 = max(na, nb + nk - 1)
    yc, uc = y - m['y_media'], u - m['u_media']
    N = len(yc)
    xp = np.array(m['theta']).reshape(-1, 1)
    Pp = p0 * np.eye(p)
    Q = q * np.eye(p)
    R = m['sigma2_residuo']
    th = np.full((N, p), np.nan)
    for k in range(k0, N):
        phi = np.array([-yc[k - i] for i in range(1, na + 1)] +
                       [uc[k - nk - j] for j in range(nb)]).reshape(1, -1)
        Pm = Pp + Q                                   # P- = P+ + Q
        S = (phi @ Pm @ phi.T)[0, 0] + R
        K = (Pm @ phi.T) / S
        xp = xp + K * (yc[k] - (phi @ xp)[0, 0])      # x+ = x- + K ytil
        Pp = Pm - K @ phi @ Pm                        # P+ = P- - K H P-
        th[k] = xp[:, 0]
    return th


def nis_janela(inov, S, W):
    return pd.Series(inov**2 / S).rolling(W, min_periods=W).mean().values


def rmse(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok])**2)))

# =============================================================================
# 0. CARGA
# =============================================================================
m = json.load(open(f'modelo_arx{SUF}.json'))
df = pd.read_csv(f'dados_rls{SUF}.csv')
dfs = pd.read_csv(f'dados_saudavel{SUF}.csv')
dref = pd.read_csv(f'dados_simulacao{SUF}.csv')          # so p/ 'y real' (avaliacao)
t = df['tempo_s'].values
y, u = df['atraso_y'].values, df['trafego_u'].values
y_real = dref['ref_atraso_sem_ruido'].values
ys, us = dfs['atraso_y'].values, dfs['trafego_u'].values
N, TS = len(t), m['TS']
na, nb, nk = m['na'], m['nb'], m['nk']
sigma2 = m['sigma2_residuo']
nomes = [f"a{i}" for i in range(1, na + 1)] + [f"b{j+1}" for j in range(nb)]
i_val = (t > m['T_EST']) & (t <= m['T_VAL'])

Q = Q_ESTADO_FATOR * sigma2     # ruido de processo = variancia do erro de equacao
R = R_MEDICAO                   # ruido de medicao
print(f"Modelo ARX({na},{nb},{nk}) | theta = "
      f"{np.array2string(np.array(m['theta']), precision=4)} | "
      f"sigma^2 (residuo) = {sigma2:.3e} ms^2")
print(f"Filtro de estado: Q = {Q:.3e} | R = {R:.3e} | Q/R = {Q/R:.1f}")

# =============================================================================
# A. KALMAN DE ESTADO
# =============================================================================
kf = kalman_estado(y, u, m, Q, R)
yo = kf['xmais']                              # y filtrado  (x+)
errcov = kf['Pmais']                          # C P+ C'
z1 = y - y_real                               # erro de y = ruido na saida
z2 = yo - y_real                              # erro de filtragem de y
print("\n[A] Filtragem (janela saudavel de validacao):")
print(f"    RMSE do y medido    vs y real = {rmse(y[i_val], y_real[i_val]):.4f} ms")
print(f"    RMSE do y filtrado  vs y real = {rmse(yo[i_val], y_real[i_val]):.4f} ms")
print(f"    ganho de Kalman medio K = {np.nanmean(kf['K'][i_val]):.3f} "
      f"(K -> 1: confia na medida; K -> 0: confia no modelo)")

# --- Discussao de Q e R (como nos comentarios do exemplo .m) ---
casos = [("Confio muito no modelo e na medida (Q=0.01, R=0.01)", 0.01, 0.01),
         ("Confio muito no modelo e pouco na medida (Q=0.01, R=1)", 0.01, 1.0),
         ("Confio pouco no modelo e muito na medida (Q=1, R=0.01)", 1.0, 0.01)]
print("\n    Sensibilidade a Q e R (valores relativos a sigma^2 do residuo, "
      "como nos comentarios do exemplo .m):")
print("    caso                                                   | K medio | "
      "RMSE filtrado vs real [ms]")
for nome, qr, rr in casos:
    kfc = kalman_estado(y, u, m, qr * sigma2, rr * sigma2)
    print(f"    {nome:<55}| {np.nanmean(kfc['K'][i_val]):7.3f} | "
          f"{rmse(kfc['xmais'][i_val], y_real[i_val]):.4f}")

# --- Previsao h passos ---
print("\n    Previsao h passos (so etapa de previsao) - RMSE na janela saudavel [ms]:")
print("    h (amostras)  h (s)  | Kalman/ARX | persistencia y[k] | media | desvio previsto")
r_now = kf['inov'][i_val]
print(f"    {'0 (u[k] conhecido)':>18} | {np.sqrt(np.nanmean(r_now**2)):9.4f}  | "
      f"{'-':>15}   | {rmse(np.full(N, m['y_media'])[i_val], y[i_val]):.4f} | "
      f"{np.sqrt(np.nanmean(kf['S'][i_val])):.4f}")
prev, prev_var = {}, {}
for h in HORIZONTES:
    pr, vr = previsao_h(kf, y, u, m, Q, R, h)
    prev[h], prev_var[h] = pr, vr
    pers = np.full(N, np.nan); pers[h:] = y[:-h]
    print(f"    {h:6d}   {h*TS:5.2f}   | {rmse(pr[i_val], y[i_val]):9.4f}  | "
          f"{rmse(pers[i_val], y[i_val]):15.4f}   | "
          f"{rmse(np.full(N, m['y_media'])[i_val], y[i_val]):.4f} | "
          f"{np.sqrt(np.nanmean(vr[i_val])):.4f}")
sd_h = np.sqrt(prev_var[H_PLOT])
p_sla = 1 - norm.cdf((SLA_MS - prev[H_PLOT]) / sd_h)

# =============================================================================
# B. KALMAN COMO IDENTIFICADOR RECURSIVO
# =============================================================================
th_kal = kalman_parametros(y, u, m, Q_PARAM, P0_PARAM)
pos = t > T_FALHA
print(f"\n[B] Kalman de parametros (q = {Q_PARAM:g}) x RLS (lambda = {m['LAMBDA_REF']}):")
for i, n_ in enumerate(nomes):
    print(f"    {n_}: saudavel(val) Kalman = {np.nanmean(th_kal[i_val, i]):.3f} | "
          f"RLS = {np.nanmean(df[f'{n_}_rls'].values[i_val]):.3f} | "
          f"pos-falha Kalman = {np.nanmean(th_kal[pos, i]):.3f} | "
          f"RLS = {np.nanmean(df[f'{n_}_rls'].values[pos]):.3f}")

# =============================================================================
# C. DETECCAO
# =============================================================================
W = int(round(JANELA_S / TS))
kf_s = kalman_estado(ys, us, m, Q, R)
stat = nis_janela(kf['inov'], kf['S'], W)
stat_s = nis_janela(kf_s['inov'], kf_s['S'], W)
thr_teo = chi2.ppf(1 - 1e-3, W) / W
ref = (t <= m['T_VAL']) & ~np.isnan(stat)
thr = FATOR_LIMIAR * np.nanmax(stat[ref])      # calibrado so no periodo saudavel

def n_eventos(alarme):
    return int(np.sum(np.diff(np.concatenate([[0], alarme.astype(int)])) == 1))

pre = (t <= T_FALHA) & ~np.isnan(stat)
fa_pre = n_eventos(stat[pre] > thr)
v_s = ~np.isnan(stat_s)
fa_sau = n_eventos(stat_s[v_s] > thr)
fa_teo = n_eventos(stat_s[v_s] > thr_teo)
idx = np.where((stat > thr) & (t > T_FALHA))[0]
idx_al = None if len(idx) == 0 else idx[0]
print(f"\n[C] Deteccao: janela = {W} amostras ({JANELA_S:.1f} s) | limiar empirico = "
      f"{thr:.2f} | limiar teorico chi2 = {thr_teo:.2f}")
print(f"    Falsos alarmes (limiar empirico): {fa_pre} eventos antes da falha | "
      f"{fa_sau} na rodada saudavel independente (300 s)")
print(f"    Com o limiar teorico chi2: {fa_teo} eventos na rodada saudavel "
      f"(residuo nao gaussiano: caudas pesadas)")
lat = None
if idx_al is not None:
    lat = t[idx_al] - T_FALHA
    print(f"    Falha em t = {T_FALHA:.1f} s | alarme em t = {t[idx_al]:.1f} s | "
          f"latencia = {lat:.1f} s")
else:
    print("    Nenhum alarme apos a falha (ajuste FATOR_LIMIAR / JANELA_S).")
print(f"    Amostras com y > {SLA_MS} ms: antes da falha = "
      f"{100*np.mean(y[t <= T_FALHA] > SLA_MS):.2f}% | depois = "
      f"{100*np.mean(y[t > T_FALHA] > SLA_MS):.2f}%")

pd.DataFrame({'tempo_s': t, 'y_medido': y, 'y_filtrado': yo,
              'inovacao': kf['inov'], 'S': kf['S'], 'ganho_K': kf['K'],
              'stat_nis_janela': stat, 'alarme': (stat > thr).astype(int),
              **{f'{n}_kalman': th_kal[:, i] for i, n in enumerate(nomes)},
              f'prev_h{H_PLOT}': prev[H_PLOT], f'p_sla_h{H_PLOT}': p_sla}
             ).to_csv(f'dados_deteccao{SUF}.csv', index=False)

# =============================================================================
# GRAFICOS
# =============================================================================
fig, ax = plt.subplots(6, 1, figsize=(13, 22))
fig.suptitle('Script 3: Filtro de Kalman, Previsao e Deteccao de Falhas - Rede 5G/OTN',
             fontsize=13, fontweight='bold')
z = (t > T_FALHA - 20) & (t <= T_FALHA + 30)

a = ax[0]
a.plot(t[z], y_real[z], color='blue', lw=3.5, alpha=0.45, label='y real (ref., so avaliacao)')
a.plot(t[z], y[z], color='green', lw=1.0, ls='--', label='y medido')
a.plot(t[z], yo[z], color='red', lw=0.9, label='y filtrado (x+)')
a.fill_between(t[z], yo[z] - 2*np.sqrt(errcov[z]), yo[z] + 2*np.sqrt(errcov[z]),
               color='red', alpha=0.15, label="+/- 2 sqrt(C P+ C')")
a.axvline(T_FALHA, color='k', ls=':', lw=1.3); a.axhline(SLA_MS, color='r', ls='--', lw=1)
a.set_title('Resposta com o Filtro de Kalman (como no exemplo .m)')
a.set_ylabel('Atraso [ms]'); a.set_xlabel('Tempo [s]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4)

a = ax[1]
a.plot(t[z], z1[z], color='green', lw=0.8, label='erro de y = ruido na saida (y medido - y real)')
a.plot(t[z], z2[z], color='red', lw=0.9, label='erro de filtragem de y (y filtrado - y real)')
a.axvline(T_FALHA, color='k', ls=':', lw=1.3); a.axhline(0, color='k', lw=0.6)
a.set_title('Erros: ruido na saida x erro de filtragem'); a.set_ylabel('Erro [ms]'); a.set_xlabel('Tempo [s]')
a.legend(fontsize=8); a.grid(True, alpha=0.4)

a = ax[2]
cmap = ['purple', 'teal', 'darkorange', 'green']
for i, n_ in enumerate(nomes):
    a.plot(t, df[f'{n_}_rls'], color=cmap[i % 4], lw=0.7, alpha=0.6,
           label=f'{n_} RLS (lambda = {m["LAMBDA_REF"]})')
    a.plot(t, th_kal[:, i], color=cmap[i % 4], lw=1.6, ls='--',
           label=f'{n_} Kalman (q = {Q_PARAM:g})')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5)
a.set_title('Parte B: Kalman como identificador recursivo x RLS (equivalencia, obs. ii)')
a.set_xlabel('Tempo [s]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4)

a = ax[3]
a.semilogy(t, stat, color='purple', lw=1.0, label='NIS em janela (rodada com falha)')
a.semilogy(dfs['tempo_s'], stat_s, color='gray', lw=0.8, alpha=0.8,
           label='NIS em janela (rodada saudavel)')
a.axhline(thr, color='red', ls='--', lw=1.3, label=f'Limiar empirico = {thr:.1f}')
a.axhline(thr_teo, color='orange', ls=':', lw=1.2,
          label=f'Limiar teorico chi2 = {thr_teo:.2f} (nao adequado)')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5, label='Falha real')
if idx_al is not None:
    a.axvline(t[idx_al], color='darkred', ls='-.', lw=1.3,
              label=f'Alarme em t = {t[idx_al]:.1f} s (+{lat:.1f} s)')
a.set_title("Parte C: media em janela de (inovacao)^2 / S, com S = H P- H' + R")
a.set_xlabel('Tempo [s]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4, which='both')

a = ax[4]
zz = (t > T_FALHA - 30) & (t <= T_FALHA + 50)
a.plot(t[zz], y[zz], color='steelblue', lw=0.7, label='y medido')
a.plot(t[zz], prev[H_PLOT][zz], color='darkorange', lw=1.0,
       label=f'Previsao {H_PLOT*TS:.1f} s a frente (so previsao, sem atualizacao)')
a.fill_between(t[zz], prev[H_PLOT][zz] - 2*sd_h[zz], prev[H_PLOT][zz] + 2*sd_h[zz],
               color='darkorange', alpha=0.2, label='+/- 2 desvios previstos')
a.axhline(SLA_MS, color='red', ls='--', lw=1.2, label='SLA = 1 ms')
a.axvline(T_FALHA, color='red', ls=':', lw=1.5)
a.set_title('Previsao (k < t) com intervalo; a perda de capacidade e exogena e nao e antecipada')
a.set_ylabel('Atraso [ms]'); a.legend(fontsize=8, ncol=2); a.grid(True, alpha=0.4)

a = ax[5]
hs = np.arange(len(HORIZONTES))
r_mod = [rmse(prev[h][i_val], y[i_val]) for h in HORIZONTES]
r_per = []
for h in HORIZONTES:
    pers = np.full(N, np.nan); pers[h:] = y[:-h]
    r_per.append(rmse(pers[i_val], y[i_val]))
r_med = [rmse(np.full(N, m['y_media'])[i_val], y[i_val])] * len(HORIZONTES)
a.bar(hs - 0.25, r_mod, 0.25, label='Kalman/ARX (previsao)', color='darkorange')
a.bar(hs, r_per, 0.25, label='Persistencia y[k]', color='steelblue')
a.bar(hs + 0.25, r_med, 0.25, label='Media saudavel', color='gray')
a.set_xticks(hs); a.set_xticklabels([f'{h} ({h*TS:.1f} s)' for h in HORIZONTES])
a.set_xlabel('Horizonte h (amostras)'); a.set_ylabel('RMSE [ms]')
a.set_title('RMSE da previsao por horizonte (janela saudavel de validacao)')
a.legend(fontsize=8); a.grid(True, alpha=0.4, axis='y')

plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.savefig(f'grafico_kalman_deteccao{SUF}.png', dpi=130, bbox_inches='tight')
print(f"[OK] Grafico salvo em 'grafico_kalman_deteccao{SUF}.png' e 'dados_deteccao{SUF}.csv'")
