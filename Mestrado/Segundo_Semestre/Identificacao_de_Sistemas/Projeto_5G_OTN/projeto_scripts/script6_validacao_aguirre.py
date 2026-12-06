"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 6: Validacao dos estimadores contra os exemplos do material (Aguirre)
==============================================================================

OBJETIVO
    Antes de confiar nos estimadores do Script 2b na planta de rede, verificar
    que a minha implementacao reproduz o comportamento mostrado nas aulas, em
    sistemas com parametros verdadeiros conhecidos.

    Convencao do Aguirre (Aulas 3 e 5), diferente da do Script 2:
        y(k) = a y(k-1) + b u(k-1) + e(k),     psi(k-1) = [y(k-1)  u(k-1)]',
        theta = [a  b]',  valores verdadeiros  a = 0,7  e  b = 0,5.
    u(k) e nu(k) brancos, gaussianos, independentes; sigma_u^2 = 1,
    sigma_nu^2 = 0,04; N = 500 amostras e 400 realizacoes.

CASOS (e = erro na equacao)
    1. e(k) = nu(k)                      ruido branco (controle: MQ nao polarizado)
    2. e(k) = 0,8 nu(k-1) + nu(k)        MA(1): Exemplos 7.2.2 e 7.2.5 (Aula 3)
    3. e(k) = 0,8 e(k-1) + nu(k)         AR(1): caso para o MQG (valor escolhido
                                         por mim; nao e um valor dos slides)
    4. y(k) = y_i(k) + nu(k)             ruido de observacao branco (Exemplo 7.5.2,
       y_i(k) = 0,7 y_i(k-1) + 0,5 u(k-1); sigma_nu^2 = 0,01, valor lido do
       slide 25 da Aula 5: conferir)

ESTIMADORES: MQ, VI-1 (instrumentos [yhat_MQ(k-1) u(k-1)]), VI-2 ([u(k-2) u(k-1)]),
             MQE (ARMAX, 10 iteracoes), MQG (filtro D'(q) = 1 + d1 q^-1, 5 iteracoes).

VERIFICACAO ANALITICA (caso 2)
    Com u(k-1) nao correlacionado com y(k-1), o limite do MQ e
        a_MQ = a + c sigma_nu^2 / sigma_y^2
    e sigma_y^2 = [b^2 sigma_u^2 + (1 + c^2) sigma_nu^2 + 2 a c sigma_nu^2] / (1 - a^2).
==============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A_V, B_V = 0.7, 0.5
SIG_U2, SIG_NU2_PADRAO, SIG_NU2_OBS = 1.0, 0.04, 0.01
N, N_MC = 500, 400
NOMES = ['MQ', 'VI-1', 'VI-2', 'MQE', 'MQG']
rng = np.random.default_rng(2026)


def gerar(caso):
    """Devolve u, y de N amostras (com descarte do transitorio)."""
    n = N + 100
    u = rng.normal(0, np.sqrt(SIG_U2), n)
    if caso == 4:
        nu = rng.normal(0, np.sqrt(SIG_NU2_OBS), n)
        yi = np.zeros(n)
        for k in range(1, n):
            yi[k] = A_V * yi[k - 1] + B_V * u[k - 1]
        y = yi + nu
    else:
        nu = rng.normal(0, np.sqrt(SIG_NU2_PADRAO), n)
        e = np.zeros(n)
        for k in range(1, n):
            if caso == 1:
                e[k] = nu[k]
            elif caso == 2:
                e[k] = 0.8 * nu[k - 1] + nu[k]
            elif caso == 3:
                e[k] = 0.8 * e[k - 1] + nu[k]
        y = np.zeros(n)
        for k in range(1, n):
            y[k] = A_V * y[k - 1] + B_V * u[k - 1] + e[k]
    return u[100:], y[100:]


def estimadores(u, y):
    Psi = np.column_stack([y[:-1], u[:-1]])        # psi(k-1) = [y(k-1) u(k-1)], alvo y(k)
    Y = y[1:]
    out = {}
    th = np.linalg.lstsq(Psi, Y, rcond=None)[0]
    out['MQ'] = th
    # VI-1: z(k-1) = [yhat_MQ(k-1)  u(k-1)]
    yhat = Psi @ th                                # yhat(k), k = 1..N-1
    Z1 = np.column_stack([np.r_[0.0, yhat[:-1]], Psi[:, 1]])[1:]
    out['VI-1'] = np.linalg.solve(Z1.T @ Psi[1:], Z1.T @ Y[1:])
    # VI-2: z(k-1) = [u(k-2)  u(k-1)]
    Z2 = np.column_stack([np.r_[0.0, Psi[:-1, 1]], Psi[:, 1]])[1:]
    out['VI-2'] = np.linalg.solve(Z2.T @ Psi[1:], Z2.T @ Y[1:])
    # MQE: y(k) = a y(k-1) + b u(k-1) + c xi(k-1) + xi(k)
    xi = Y - Psi @ th
    for _ in range(10):
        X = np.column_stack([Psi[1:], xi[:-1]])
        tht = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
        xi = np.r_[0.0, Y[1:] - X @ tht]
    out['MQE'] = tht[:2]
    # MQG: D'(q) = 1 + d1 q^-1
    d1 = 0.0
    for _ in range(5):
        ys = np.r_[y[0], y[1:] + d1 * y[:-1]]
        us = np.r_[u[0], u[1:] + d1 * u[:-1]]
        Ps = np.column_stack([ys[:-1], us[:-1]])
        thg = np.linalg.lstsq(Ps, ys[1:], rcond=None)[0]
        xg = Y - Psi @ thg
        d1 = -float(xg[1:] @ xg[:-1]) / float(xg[:-1] @ xg[:-1])
    out['MQG'] = thg
    return out


titulos = {1: 'e(k) = nu(k)  (ruido branco)',
           2: 'e(k) = 0,8 nu(k-1) + nu(k)  (MA(1))',
           3: 'e(k) = 0,8 e(k-1) + nu(k)  (AR(1))',
           4: 'ruido de observacao branco (sigma^2 = 0,01)'}
resultados = {}
for caso in [1, 2, 3, 4]:
    amostras = {k: np.zeros((N_MC, 2)) for k in NOMES}
    for i in range(N_MC):
        u, y = gerar(caso)
        r = estimadores(u, y)
        for k in NOMES:
            amostras[k][i] = r[k]
    resultados[caso] = amostras

print(f"Validacao com os exemplos do Aguirre: N = {N}, {N_MC} realizacoes, "
      f"valores verdadeiros a = {A_V}, b = {B_V}\n")
for caso in [1, 2, 3, 4]:
    print(f"Caso {caso}: {titulos[caso]}")
    print("   estimador |  a: media  dp   vies  |  b: media  dp   vies")
    for k in NOMES:
        A = resultados[caso][k]
        print(f"   {k:<9} | {A[:,0].mean():7.3f} {A[:,0].std(ddof=1):6.3f} {A[:,0].mean()-A_V:+6.3f} | "
              f"{A[:,1].mean():7.3f} {A[:,1].std(ddof=1):6.3f} {A[:,1].mean()-B_V:+6.3f}")
    print()

# verificacao analitica do vies do MQ no caso 2
c, s2n = 0.8, SIG_NU2_PADRAO
sy2 = (B_V**2 * SIG_U2 + (1 + c**2) * s2n + 2 * A_V * c * s2n) / (1 - A_V**2)
a_mq_teo = A_V + c * s2n / sy2
a_mq_sim = resultados[2]['MQ'][:, 0].mean()
ep = resultados[2]['MQ'][:, 0].std(ddof=1) / np.sqrt(N_MC)
print(f"Verificacao analitica (caso 2): sigma_y^2 = {sy2:.4f}; limite do MQ para 'a' = {a_mq_teo:.4f}; "
      f"media simulada = {a_mq_sim:.4f} (erro-padrao da media = {ep:.4f}; "
      f"em N = {N} ainda ha um pequeno vies de amostra finita)")

# histogramas do caso 2 (como nas Figuras 7.1/7.3 dos slides)
fig, ax = plt.subplots(len(NOMES), 2, figsize=(10, 11), sharex='col')
for i, k in enumerate(NOMES):
    for j, (p, vv) in enumerate([('a', A_V), ('b', B_V)]):
        a = ax[i, j]
        a.hist(resultados[2][k][:, j], bins=25, color='tab:blue', alpha=0.8)
        a.axvline(vv, color='k', lw=1.5, label='valor verdadeiro')
        a.axvline(resultados[2][k][:, j].mean(), color='red', lw=1.5, label='media')
        a.set_title(f'{k}: {p}  (media = {resultados[2][k][:, j].mean():.3f}, '
                    f'dp = {resultados[2][k][:, j].std(ddof=1):.3f})', fontsize=9)
ax[0, 0].legend(fontsize=7)
ax[-1, 0].set_xlabel('a'); ax[-1, 1].set_xlabel('b')
fig.suptitle('Script 6: caso 2 (erro MA(1)), 400 realizacoes: a = 0,7 e b = 0,5',
             fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('grafico_validacao_aguirre.png', dpi=130, bbox_inches='tight')
print("[OK] 'grafico_validacao_aguirre.png' salvo.")
