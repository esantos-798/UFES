"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 9: Comparacao do filtro de Kalman de estado com as tres combinacoes de
          Q e R do exemplo1c.m do material da disciplina
==============================================================================

OBJETIVO
    Reproduzir, sobre os dados do projeto, a comparacao do exemplo1c.m:
    y real (referencia, so para avaliacao), y medido e y filtrado, para as tres
    combinacoes de confianca do exemplo:
        Q = 0,01 e R = 0,01  (confio muito no modelo e na medida)
        Q = 0,01 e R = 1     (confio muito no modelo e pouco na medida)
        Q = 1    e R = 0,01  (confio pouco no modelo e muito na medida)

    Os valores do exemplo sao adimensionais. Aqui Q e R sao escalados pela
    variancia do residuo do modelo ARX (sigma^2), para que "confiar" tenha o
    mesmo sentido: Q_eq = q * sigma^2 e R_eq = r * sigma^2. Assim, q = 0,01 e
    r = 0,01 significam um processo e uma medida com erro muito menor que o
    residuo do modelo, o que corresponde ao caso "confio muito nos dois".

MODELO (convencao das aulas, mesma do Script 3)
    x[k+1] = Phi x[k] + Gamma u[k] + T w[k]
    y[k+1] = H x[k+1] + v[k+1]
    com x = [y(k), ..., y(k-na+1)]' e o ARX(1,1,0) identificado no Script 2.

SAIDAS
    - Tabela com RMSE(y filtrado, y real), RMSE(y medido, y real) e ganho medio
      de Kalman para cada combinacao, na janela saudavel (t entre 100 e 150 s).
    - grafico_comparacao_QR.png, no estilo do exemplo1c.m (y real, y filtrado,
      y medido) e a figura dos erros.

NOTA DE INTERPRETACAO
    O exemplo1c.m mostra que, quando o ruido de medicao e pequeno, o filtro com
    R pequeno segue a medida, e o filtro com R grande segue o modelo. Esse
    comportamento deve aparecer aqui; se nao aparecer, e um sinal de erro de
    implementacao ou de escala, e o script deve ser revisado antes de qualquer
    conclusao.
==============================================================================
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURACAO
# =============================================================================
TS_CENARIO = 100           # periodo de polling em ms (100 ou 20)
JANELA = (100.0, 150.0)   # janela saudavel usada para a comparacao [s]
COMBINACOES = [
    ("Q=0,01 R=0,01 (confio em ambos)", 0.01, 0.01),
    ("Q=0,01 R=1 (confio no modelo)", 0.01, 1.0),
    ("Q=1 R=0,01 (confio na medida)", 1.0, 0.01),
]

sufixo = f"_Ts{TS_CENARIO}ms"
m = json.load(open(f'modelo_arx{sufixo}.json'))
df = pd.read_csv(f'dados_rls{sufixo}.csv')
dref = pd.read_csv(f'dados_simulacao{sufixo}.csv')

t = df['tempo_s'].values
y = df['atraso_y'].values                  # y medido (com ruido de medicao)
u = df['trafego_u'].values                 # entrada medida
y_real = dref['ref_atraso_sem_ruido'].values   # so para avaliacao
na, nb, nk = m['na'], m['nb'], m['nk']
assert na == 1 and nk == 0 and nb in (1, 2), \
    "Este script trata ARX(1,1,0) ou ARX(1,2,0), as ordens escolhidas no Script 2."
a1 = m['theta'][0]
b_coef = np.array(m['theta'][1:1 + nb])     # b1 (e b2, se nb = 2)
sigma2 = m['sigma2_residuo']
y_media, u_media = m['y_media'], m['u_media']


def kalman_estado(q_eq, r_eq):
    """Filtro de Kalman de estado, eqs. 10.b, 10.c, 11, 12 e 15 da disciplina.
    x[k] = atraso centrado; Phi = -a1; Gamma*u = sum_j b_j*u(k-j); H = 1; T = 1."""
    Phi = -a1
    H = 1.0
    T = 1.0
    yc = y - y_media
    uc = u - u_media
    N = len(yc)
    if N < 2:
        raise ValueError("serie curta demais")
    x_plus = yc[0]
    P_plus = r_eq
    xs = np.full(N, np.nan)
    Ks = np.full(N, np.nan)
    for k in range(N - 1):
        # previsao (eqs. 10.b e 10.c): x-[k+1] = Phi x+[k] + b1 u[k]
        x_minus = Phi * x_plus + sum(b_coef[j] * uc[k - j] for j in range(nb) if k - j >= 0)
        P_minus = Phi * P_plus * Phi + T * q_eq * T
        # atualizacao (eqs. 11, 12, 15) com a medida y[k+1]
        S = H * P_minus * H + r_eq
        K = P_minus * H / S
        x_plus = x_minus + K * (yc[k + 1] - H * x_minus)
        P_plus = P_minus - K * H * P_minus
        xs[k + 1] = x_plus
        Ks[k + 1] = K
    return xs + y_media, Ks


def rmse(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


janela = (t >= JANELA[0]) & (t <= JANELA[1])
print(f"Cenario Ts = {TS_CENARIO} ms | ARX({na},{nb},{nk}) | a1 = {a1:.4f} | "
      f"b = {np.array2string(b_coef, precision=4)} | sigma^2 do residuo = {sigma2:.3e}")
print(f"Janela de comparacao: {JANELA[0]:.0f}-{JANELA[1]:.0f} s (saudavel)\n")
print(f"{'combinacao':<34} | {'RMSE filtrado':>14} | {'RMSE medido':>12} | {'ganho K medio':>13}")

resultados = {}
for nome, q, r in COMBINACOES:
    yf, K = kalman_estado(q * sigma2, r * sigma2)
    resultados[nome] = (yf, K)
    print(f"{nome:<34} | {rmse(yf[janela], y_real[janela]):14.5f} | "
          f"{rmse(y[janela], y_real[janela]):12.5f} | {np.nanmean(K[janela]):13.4f}")

# =============================================================================
# GRAFICO (estilo do exemplo1c.m: y real, y filtrado, y medido)
# =============================================================================
z = (t >= 100) & (t <= 130)
fig, ax = plt.subplots(len(COMBINACOES), 1, figsize=(12, 3.2 * len(COMBINACOES)), sharex=True)
for a, (nome, q, r) in zip(ax, COMBINACOES):
    yf, K = resultados[nome]
    a.plot(t[z], y_real[z], 'b', lw=1.2, label='y real')
    a.plot(t[z], yf[z], 'r', lw=1.0, label='y filtrado')
    a.plot(t[z], y[z], 'g', lw=0.6, alpha=0.7, label='y medido')
    a.set_title(nome + f"  |  K medio = {np.nanmean(K[janela]):.3f}")
    a.set_ylabel('Atraso [ms]')
    a.grid(True, alpha=0.4)
    a.legend(fontsize=8, ncol=3)
ax[-1].set_xlabel('Tempo [s]')
fig.suptitle(f'Script 9: comparacao com as combinacoes de Q e R do exemplo1c.m (Ts = {TS_CENARIO} ms)',
             fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'grafico_comparacao_QR{sufixo}.png', dpi=130, bbox_inches='tight')
print(f"\n[OK] grafico_comparacao_QR{sufixo}.png salvo.")
