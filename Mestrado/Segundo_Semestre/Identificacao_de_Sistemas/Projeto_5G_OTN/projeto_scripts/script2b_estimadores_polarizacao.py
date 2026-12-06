"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 2b: Estimadores nao polarizados (MQ, VI, MQE, MQG) + Monte Carlo
==============================================================================

OBJETIVO
    Verificar, com os estimadores das Aulas 2, 3 e 5, se o ARX(1,1,0)
    identificado por MQ (Script 2) sofre polarizacao relevante.

    Convencao das aulas (Aula 1 e notas de 14/10):
        y(k) = -a1 y(k-1) + b1 u(k) + e(k),   psi(k) = [-y(k-1)  u(k)]',
        theta = [a1  b1]'

ESTIMADORES (todos sobre a mesma janela de estimacao)
    MQ   Minimos quadrados:  theta = [Psi'Psi]^-1 Psi'y
         (consistente se e branco, ou se u e e independentes e sem regressor de saida)
    VI   Variaveis instrumentais (Aula 5):  theta = [Z'Psi]^-1 Z'y
         VI-1: z(k) = [-yhat_MQ(k-1)  u(k)]'    (instrumento do slide 24)
         VI-2: z(k) = [ u(k-1)  u(k)]'          (so entradas)
    MQE  Minimos quadrados estendido (Aula 3, slides 10-12): ARMAX, com o residuo
         xi(k-1) como regressor do ruido; psi* = [-y(k-1)  u(k)  xi(k-1)]'.
         Regressao pseudolinear: 10 iteracoes.
    MQG  Minimos quadrados generalizados (Aula 3, slides 13-16): filtro
         descorrelacionador D'(q) = 1 + d1 q^-1 estimado a partir dos residuos;
         sinais y e u filtrados; 5 iteracoes.

MONTE CARLO (como nos exemplos do Aguirre): N_MC rodadas saudaveis independentes
    (sementes diferentes) da planta do Script 1; cada uma gera uma estimativa de
    cada estimador. Histogramas e media/desvio-padrao.

LIMITACAO IMPORTANTE
    A planta NAO e um ARX exato, entao nao existe "valor verdadeiro" de theta.
    O Monte Carlo mede a VARIANCIA de cada estimador e as DIFERENCAS ENTRE
    estimadores; diferenca grande entre MQ e VI/MQE (comparada ao desvio) seria
    indicio de polarizacao, mas nao a prova contra um valor conhecido.
==============================================================================
"""

import json
import sys, os
TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get('TS_MS', 100))   # periodo de polling [ms]
SUF = f'_Ts{TS_MS}ms'     # sufixo dos arquivos do cenario
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import script1_simulacao_fila as sim

N_MC       = 200       # numero de realizacoes (Aguirre usa 400)
T_JANELA   = 100.0     # janela de estimacao [s] (igual ao Script 2)
IT_MQE     = 10        # iteracoes do MQE
IT_MQG     = 5         # iteracoes do MQG
NOMES      = ['MQ', 'VI-1', 'VI-2', 'MQE', 'MQG']

# Estrutura fixa ARX(1,1,0) (a do Script 2 em Ts = 100 ms), para comparar os estimadores
# da mesma forma em qualquer cenario de Ts.


def estimadores(u, y):
    """u, y: series da janela de estimacao (nao centradas). Devolve dict nome -> (a1, b1)."""
    u = u - u.mean(); y = y - y.mean()
    Psi = np.column_stack([-y[:-1], u[1:]])           # psi(k) = [-y(k-1)  u(k)]
    Y = y[1:]
    out = {}
    # --- MQ
    th = np.linalg.lstsq(Psi, Y, rcond=None)[0]
    out['MQ'] = th
    # --- VI-1: z(k) = [-yhat(k-1)  u(k)]
    yhat = Psi @ th                                   # yhat(k), k = 1..N-1
    Z1 = np.column_stack([-np.r_[0.0, yhat[:-1]], Psi[:, 1]])[1:]
    out['VI-1'] = np.linalg.solve(Z1.T @ Psi[1:], Z1.T @ Y[1:])
    # --- VI-2: z(k) = [u(k-1)  u(k)]
    Z2 = np.column_stack([np.r_[0.0, Psi[:-1, 1]], Psi[:, 1]])[1:]
    out['VI-2'] = np.linalg.solve(Z2.T @ Psi[1:], Z2.T @ Y[1:])
    # --- MQE (ARMAX, regressao pseudolinear)
    xi = Y - Psi @ th
    for _ in range(IT_MQE):
        X = np.column_stack([Psi[1:], xi[:-1]])
        tht = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
        xi = np.r_[0.0, Y[1:] - X @ tht]
    out['MQE'] = tht[:2]
    # --- MQG (filtro D'(q) = 1 + d1 q^-1)
    d1 = 0.0
    for _ in range(IT_MQG):
        ys = np.r_[y[0], y[1:] + d1 * y[:-1]]         # y*(k) = y(k) + d1 y(k-1)
        us = np.r_[u[0], u[1:] + d1 * u[:-1]]
        Ps = np.column_stack([-ys[:-1], us[1:]])
        thg = np.linalg.lstsq(Ps, ys[1:], rcond=None)[0]
        xi_g = Y - Psi @ thg                          # residuo com os dados originais
        d1 = -float(xi_g[1:] @ xi_g[:-1]) / float(xi_g[:-1] @ xi_g[:-1])
    out['MQG'] = thg
    return out


def ac1(e):
    e = e - e.mean()
    return float(e[1:] @ e[:-1] / (e @ e))

# =============================================================================
# 1. DADOS DO PROJETO (janela de estimacao)
# =============================================================================
df = pd.read_csv(f'dados_simulacao{SUF}.csv')
w = (df['tempo_s'] <= T_JANELA).values
u0, y0 = df['trafego_u'].values[w], df['atraso_y'].values[w]
est = estimadores(u0, y0)

# erro-padrao do MQ (Aula 2, slide 33: cov = sigma^2 [Psi'Psi]^-1, valido p/ erro branco)
uc, yc = u0 - u0.mean(), y0 - y0.mean()
Psi0 = np.column_stack([-yc[:-1], uc[1:]]); Y0 = yc[1:]
res0 = Y0 - Psi0 @ est['MQ']
se = np.sqrt(np.diag(res0.var() * np.linalg.inv(Psi0.T @ Psi0)))
print(f"Dados do projeto (janela t <= {T_JANELA:.0f} s, N = {len(Y0)}):")
print(f"   autocorrelacao do residuo MQ no lag 1 = {ac1(res0):.3f}  "
      f"(limite 95% = +/-{1.96/np.sqrt(len(Y0)):.3f})")
print("   estimador |    a1    |    b1   | (a1 - a1_MQ)/ep(a1)")
for k in NOMES:
    a, b = est[k]
    print(f"   {k:<9} | {a:8.4f} | {b:7.4f} | {(a - est['MQ'][0]) / se[0]:+.2f}")
print(f"   erro-padrao do MQ (formula): ep(a1) = {se[0]:.4f} | ep(b1) = {se[1]:.4f}")

# =============================================================================
# 2. MONTE CARLO
# =============================================================================
print(f"\nMonte Carlo: {N_MC} rodadas saudaveis independentes de {T_JANELA:.0f} s ...")
sim.T_TOTAL = T_JANELA
amostras = {k: np.zeros((N_MC, 2)) for k in NOMES}
se_mq = np.zeros((N_MC, 2))
for i in range(N_MC):
    d = sim.simular(1000 + i, com_falha=False)
    r = estimadores(d['trafego_u'].values, d['atraso_y'].values)
    for k in NOMES:
        amostras[k][i] = r[k]
    uc_, yc_ = d['trafego_u'].values - d['trafego_u'].mean(), d['atraso_y'].values - d['atraso_y'].mean()
    P_ = np.column_stack([-yc_[:-1], uc_[1:]]); e_ = yc_[1:] - P_ @ r['MQ']
    se_mq[i] = np.sqrt(np.diag(e_.var() * np.linalg.inv(P_.T @ P_)))

print("\n   estimador |  a1: media  desvio  |  b1: media  desvio | media(a1) - media(a1_MQ), em desvios do MQ")
sd_mq_a = amostras['MQ'][:, 0].std(ddof=1)
for k in NOMES:
    A = amostras[k]
    print(f"   {k:<9} | {A[:,0].mean():9.4f} {A[:,0].std(ddof=1):7.4f} | "
          f"{A[:,1].mean():9.4f} {A[:,1].std(ddof=1):7.4f} | "
          f"{(A[:,0].mean() - amostras['MQ'][:,0].mean()) / sd_mq_a:+.2f}")
print(f"\n   Desvio do MQ entre rodadas: a1 = {amostras['MQ'][:,0].std(ddof=1):.4f}, "
      f"b1 = {amostras['MQ'][:,1].std(ddof=1):.4f}")
print(f"   Erro-padrao pela formula (media das rodadas): a1 = {se_mq[:,0].mean():.4f}, "
      f"b1 = {se_mq[:,1].mean():.4f}  (coincidem se a formula de erro branco vale)")

pd.DataFrame({f'{k}_{p}': amostras[k][:, j] for k in NOMES for j, p in enumerate(['a1', 'b1'])}
             ).to_csv(f'monte_carlo_estimadores{SUF}.csv', index=False)

# =============================================================================
# 3. GRAFICO (histogramas como nos exemplos do Aguirre)
# =============================================================================
fig, ax = plt.subplots(len(NOMES), 2, figsize=(11, 12), sharex='col')
for i, k in enumerate(NOMES):
    for j, p in enumerate(['a1', 'b1']):
        a = ax[i, j]
        a.hist(amostras[k][:, j], bins=25, color='tab:blue', alpha=0.8)
        a.axvline(amostras[k][:, j].mean(), color='red', lw=1.5)
        a.axvline(amostras['MQ'][:, j].mean(), color='k', ls=':', lw=1)
        a.set_title(f'{k}: {p}  (media = {amostras[k][:, j].mean():.3f}, '
                    f'dp = {amostras[k][:, j].std(ddof=1):.3f})', fontsize=9)
ax[-1, 0].set_xlabel('a1'); ax[-1, 1].set_xlabel('b1')
fig.suptitle(f'Script 2b: histogramas das estimativas ({N_MC} rodadas); '
             'linha preta pontilhada = media do MQ', fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'grafico_estimadores{SUF}.png', dpi=130, bbox_inches='tight')
print(f"[OK] 'grafico_estimadores{SUF}.png' e 'monte_carlo_estimadores{SUF}.csv' salvos.")
