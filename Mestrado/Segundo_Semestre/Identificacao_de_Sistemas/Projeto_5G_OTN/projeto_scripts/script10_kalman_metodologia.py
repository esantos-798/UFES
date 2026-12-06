"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 10: Filtro de Kalman com a metodologia da disciplina e testes de consistencia
==============================================================================

ESCOPO (deliberadamente pequeno)
    1. Modelo de estado da aula (x[k+1] = Phi x[k] + Gamma u[k] + T w[k];
       y[k+1] = H x[k+1] + v[k+1]) com o ARX identificado no Script 2.
    2. Recursao da aula: previsao (eqs. 10.b, 10.c), inovacao (eq. 10.a),
       covariancia S (eq. 8), ganho (eq. 11), correcao (eqs. 12 e 15).
    3. Comparacao no estilo do exemplo1c.m: y real, y filtrado e y medido,
       para as tres combinacoes de Q e R do exemplo.
    4. Testes de consistencia do filtro (quando o modelo de ruido esta correto):
       (a) a inovacao normalizada nu^2/S tem media 1;
       (b) a inovacao e branca (autocorrelacao nula em lags >= 1);
       (c) o erro de estimacao cai dentro de +/- 2 desvios previstos ~95% das vezes
           (a faixa sqrt(C P+ C') do exemplo1c.m).

NAO FAZ
    EKF/UKF (modelo linear), detecao de falhas (fica para o Script 3), nem
    otimizacao de Q e R.

ENTRADA: modelo_arx_Ts*.json, dados_rls_Ts*.csv, dados_simulacao_Ts*.csv
          (gerados pelos Scripts 1 e 2). Uso: python script10_kalman_metodologia.py 100
==============================================================================
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SUF = f"_Ts{TS_MS}ms"
JANELA = (100.0, 150.0)          # janela saudavel de avaliacao [s]
RUIDO_SENSOR_MS = 0.01                # desvio do ruido de medicao do Script 1 (conhecido por construcao)
COMBINACOES = [("Q=0,01 R=0,01", 0.01, 0.01),
               ("Q=0,01 R=1", 0.01, 1.0),
               ("Q=1 R=0,01", 1.0, 0.01),
               ("Q=sig2 R=sensor", 1.0, RUIDO_SENSOR_MS ** 2)]   # R ABSOLUTO em ms^2 (1e-4)
R_ABSOLUTO = {"Q=sig2 R=sensor"}

m = json.load(open(f'modelo_arx{SUF}.json'))
df = pd.read_csv(f'dados_rls{SUF}.csv')
dref = pd.read_csv(f'dados_simulacao{SUF}.csv')
t = df['tempo_s'].values
y = df['atraso_y'].values
u = df['trafego_u'].values
y_real = dref['ref_atraso_sem_ruido'].values
na, nb, nk = m['na'], m['nb'], m['nk']
assert na == 1 and nk == 0 and nb in (1, 2), "Script preparado para ARX(1,1,0) e ARX(1,2,0)."
a1 = m['theta'][0]
b = np.array(m['theta'][1:1 + nb])
sigma2 = m['sigma2_residuo']
y_media, u_media = m['y_media'], m['u_media']
janela = (t >= JANELA[0]) & (t <= JANELA[1])


def kalman(q_eq, r_eq):
    """Recursao da aula, escalar (H = 1, T = 1). Retorna y filtrado, P+, inovacao, S, K."""
    Phi, H, T = -a1, 1.0, 1.0
    yc, uc = y - y_media, u - u_media
    N = len(yc)
    x_plus, P_plus = yc[0], r_eq
    xf = np.full(N, np.nan); Pp = np.full(N, np.nan)
    inov = np.full(N, np.nan); S_ = np.full(N, np.nan); K_ = np.full(N, np.nan)
    for k in range(N - 1):
        x_minus = Phi * x_plus + sum(b[j] * uc[k - j] for j in range(nb) if k - j >= 0)  # eq. 10.b
        P_minus = Phi * P_plus * Phi + T * q_eq * T                                        # eq. 10.c
        nu = yc[k + 1] - H * x_minus                                                       # eq. 10.a
        S = H * P_minus * H + r_eq                                                         # eq. 8
        K = P_minus * H / S                                                                # eq. 11
        x_plus = x_minus + K * nu                                                          # eq. 12
        P_plus = P_minus - K * H * P_minus                                                 # eq. 15
        xf[k + 1], Pp[k + 1] = x_plus, P_plus
        inov[k + 1], S_[k + 1], K_[k + 1] = nu, S, K
    return xf + y_media, Pp, inov, S_, K_


def rmse(a, b_):
    ok = ~np.isnan(a) & ~np.isnan(b_)
    return float(np.sqrt(np.mean((a[ok] - b_[ok]) ** 2)))


def autocorr(x, lag=1):
    x = x[~np.isnan(x)]
    x = x - x.mean()
    return float(x[lag:] @ x[:-lag] / (x @ x))


print(f"Cenario Ts = {TS_MS} ms | ARX({na},{nb},{nk}) | a1 = {a1:.4f} | b = {np.array2string(b, precision=4)} "
      f"| sigma^2 residuo = {sigma2:.3e}")
print(f"Janela de avaliacao: {JANELA[0]:.0f}-{JANELA[1]:.0f} s\n")
print(f"{'combinacao':<16} | {'RMSE filt.':>10} | {'RMSE med.':>9} | {'K medio':>7} | "
      f"{'NIS medio':>9} | {'ac1 inov.':>9} | {'cobertura 2sig':>14}")

resultados = {}
for nome, q, r in COMBINACOES:
    r_eq = r if nome in R_ABSOLUTO else r * sigma2
    xf, Pp, inov, S, K = kalman(q * sigma2, r_eq)
    resultados[nome] = (xf, Pp, inov, S, K)
    nis = inov[janela] ** 2 / S[janela]                         # (a) deve ter media ~ 1
    ac1 = autocorr(inov[janela])                                 # (b) deve ser ~ 0
    dentro = np.abs(y_real[janela] - xf[janela]) <= 2 * np.sqrt(Pp[janela])   # (c) ~ 95%
    print(f"{nome:<16} | {rmse(xf[janela], y_real[janela]):10.5f} | "
          f"{rmse(y[janela], y_real[janela]):9.5f} | {np.nanmean(K[janela]):7.3f} | "
          f"{np.nanmean(nis):9.3f} | {ac1:+9.3f} | {100*np.mean(dentro):13.1f}%")

# -----------------------------------------------------------------------------
# Figura 1: y real, y filtrado e y medido (estilo exemplo1c.m), tres combinacoes
# -----------------------------------------------------------------------------
z = (t >= 100) & (t <= 130)
fig, ax = plt.subplots(len(COMBINACOES), 1, figsize=(11, 3 * len(COMBINACOES)), sharex=True)
for a, (nome, q, r) in zip(ax, COMBINACOES):
    xf = resultados[nome][0]
    a.plot(t[z], y_real[z], 'b', lw=1.2, label='y real')
    a.plot(t[z], xf[z], 'r', lw=1.0, label='y filtrado')
    a.plot(t[z], y[z], 'g', lw=0.6, alpha=0.7, label='y medido')
    a.set_title(f"{nome} (K medio = {np.nanmean(resultados[nome][4][janela]):.3f})", fontsize=10)
    a.set_ylabel('Atraso [ms]'); a.grid(True, alpha=0.4); a.legend(fontsize=8, ncol=3)
ax[-1].set_xlabel('Tempo [s]')
fig.suptitle(f'Filtro de Kalman com as combinacoes de Q e R do exemplo1c.m (Ts = {TS_MS} ms)',
             fontsize=11, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'fig1_kalman_QR{SUF}.png', dpi=130, bbox_inches='tight')

# -----------------------------------------------------------------------------
# Figura 2: consistencia (histograma da inovacao normalizada e autocorrelacao)
# -----------------------------------------------------------------------------
nome, q, r = COMBINACOES[-1]   # diagnostico feito na combinacao calibrada
_, _, inov, S, _ = resultados[nome]
nu_norm = inov[janela] / np.sqrt(S[janela])
fig, (a1_, a2_) = plt.subplots(1, 2, figsize=(11, 4))
a1_.hist(nu_norm[~np.isnan(nu_norm)], bins=40, density=True, color='tab:blue', alpha=0.7)
xs = np.linspace(-4, 4, 200)
a1_.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), 'r', lw=1.5, label='N(0,1)')
a1_.set_title(f'Inovacao normalizada nu/sqrt(S) ({nome})', fontsize=10)
a1_.legend(); a1_.grid(True, alpha=0.4)
lags = np.arange(0, 21)
acf = [autocorr(inov[janela], l) if l > 0 else 1.0 for l in lags]
lim = 1.96 / np.sqrt(np.sum(janela))
a2_.stem(lags, acf, basefmt=' ')
a2_.axhline(lim, color='r', ls='--'); a2_.axhline(-lim, color='r', ls='--')
a2_.set_title('Autocorrelacao da inovacao (limite 95%)', fontsize=10)
a2_.set_xlabel('lag'); a2_.grid(True, alpha=0.4)
fig.suptitle(f'Testes de consistencia do filtro (Ts = {TS_MS} ms)', fontsize=11, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(f'fig2_consistencia{SUF}.png', dpi=130, bbox_inches='tight')
print(f"\n[OK] fig1_kalman_QR{SUF}.png e fig2_consistencia{SUF}.png salvos.")
