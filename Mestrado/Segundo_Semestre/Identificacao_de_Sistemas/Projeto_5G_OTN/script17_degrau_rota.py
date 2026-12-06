"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 17 (PLANO B): Estimacao do degrau de latencia de uma troca de rota
==============================================================================

PROBLEMA
    Um chaveamento 1+1 ou restauracao muda o caminho do trafego. A latencia de
    propagacao muda em degrau: Delta = (L_prot - L_work) * 4,9 us/km. Queremos
    ESTIMAR Delta a partir da serie medida y, e nao apenas detecta-lo.

MODELO (estado aumentado, convencao das aulas)
    s[k] = [x[k], d[k]]'  com x = atraso de fila (ARX) e d = desvio de latencia
    x[k+1] = Phi x[k] + Gamma u[k] + w[k]        (dinamica do ARX, sem d)
    d[k+1] = d[k] + w_d[k]                      (passeio aleatorio: d constante,
                                                  com pequena variancia q)
    y[k]   = x[k] + d[k] + v[k]                 (medida com ruido do sensor)

    O filtro estima x e d; a estimativa de d e o degrau de latencia.

PROTOCOLO
    - Modelo ARX(1,2,0): mediana de 20 calibracoes (sementes 5000-5019), sem degrau.
    - Rodadas de 200 s; degrau Delta em t = 100 s (zero, 10 us, 100 us).
    - Erro de estimacao de Delta em t = 100 + {5, 10, 30, 60} s, em 30 rodadas.
    - Linha de base ingenua: diferenca das medias de y antes e depois do
      evento (sem modelo), para mostrar o ganho do modelo.
==============================================================================
"""

import numpy as np
import pandas as pd
import script1_simulacao_fila as sim

TS = 0.02
T_TOTAL, T_EVENTO = 200.0, 100.0
DELTAS_US = [0.0, 10.0, 100.0]
N_RODADAS = 30
CAL_SEED = 999
R_SENSOR = 0.01 ** 2             # ms^2 (ruido do sensor = 10 us)
Q_D = 1e-7                       # ms^2 por amostra: variancia do passeio aleatorio de d
INSTANTES_S = [5.0, 10.0, 30.0, 60.0]

sim.TS = TS
sim.T_TOTAL = T_TOTAL
sim.T_FALHA = 1e9
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0
sim.C_FALHA = 10.0


def rodada(seed):
    d = sim.simular(seed, com_falha=False)
    return d['tempo_s'].values, d['trafego_u'].values, d['atraso_y'].values


def identificar(t, u, y):
    w = t <= 60.0
    uu, yy = u[w] - u[w].mean(), y[w] - y[w].mean()
    P = np.column_stack([-yy[1:-1], uu[2:], uu[1:-1]])
    Y = yy[2:]
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    return th, np.mean((Y - P @ th) ** 2), u[w].mean(), y[w].mean()


def kalman_degrau(t, u, y, th, s2, u_m, y_m):
    """Kalman com estado aumentado [x, d]. Retorna a estimativa de d (ms) ao longo do tempo."""
    a1, b1, b2 = th
    Phi = -a1
    yc, uc = y - y_m, u - u_m
    N = len(yc)
    s = np.array([yc[0], 0.0])
    P = np.diag([R_SENSOR, 1e-2])
    A = np.array([[Phi, 0.0], [0.0, 1.0]])
    Qm = np.diag([s2, Q_D])
    H = np.array([1.0, 1.0])
    dhat = np.zeros(N)
    for k in range(N - 1):
        # previsao: x recebe a entrada do ARX (b1 u[k] + b2 u[k-1]); d passa adiante
        ux = b1 * uc[k + 1] + b2 * uc[k]
        s_m = A @ s + np.array([ux, 0.0])
        P_m = A @ P @ A.T + Qm
        # atualizacao com a medida y[k+1]
        S = H @ P_m @ H + R_SENSOR
        K = P_m @ H / S
        s = s_m + K * (yc[k + 1] - H @ s_m)
        P = P_m - np.outer(K, H @ P_m)
        dhat[k + 1] = s[1]
    return dhat


def ingenuo(t, y):
    """Linha de base: diferenca de medias de y (depois - antes), sem modelo."""
    antes = y[(t > T_EVENTO - 20) & (t <= T_EVENTO)].mean()
    depois = y[(t > T_EVENTO + 5) & (t <= T_EVENTO + 25)].mean()
    return depois - antes


# -----------------------------------------------------------------------------
# 1. Modelo de calibracao (sem degrau)
# -----------------------------------------------------------------------------
_cal = [identificar(*rodada(sem)) for sem in range(5000, 5020)]   # protocolo: mediana de 20 calibracoes
th = np.median(np.array([c[0] for c in _cal]), axis=0)
s2 = float(np.median([c[1] for c in _cal]))
u_m = float(np.median([c[2] for c in _cal]))
y_m = float(np.median([c[3] for c in _cal]))
print(f"ARX(1,2,0): a1 = {th[0]:.4f}, b = ({th[1]:.4f}, {th[2]:.4f}), sigma^2 = {s2:.3e} ms^2")
print(f"Ruido do resido de modelo = {np.sqrt(s2)*1000:.0f} us (1 sigma)")

if __name__ == '__main__':
    # -----------------------------------------------------------------------------
    # 2. Rodadas com degrau conhecido
    # -----------------------------------------------------------------------------
    linhas = []
    for delta_us in DELTAS_US:
        for i in range(N_RODADAS):
            seed = 30000 + i
            t, u, y = rodada(seed)
            y = y.copy()
            y[t >= T_EVENTO] += delta_us / 1000.0       # degrau em ms
            dh = kalman_degrau(t, u, y, th, s2, u_m, y_m)
            base = ingenuo(t, y)
            linha = {'delta_true_us': delta_us, 'seed': seed, 'ingenuo_us': base * 1000.0}
            for T in INSTANTES_S:
                idx = np.argmin(np.abs(t - (T_EVENTO + T)))
                linha[f'est_us_t{int(T)}'] = dh[idx] * 1000.0
            linhas.append(linha)

    df = pd.DataFrame(linhas)
    df.to_csv('degrau_rota_resultados.csv', index=False)

    # -----------------------------------------------------------------------------
    # 3. Resumo: vies, desvio e erro absoluto em cada instante
    # -----------------------------------------------------------------------------
    print(f"\nDegrau verdadeiro vs. estimado pelo Kalman com estado aumentado ({N_RODADAS} rodadas):")
    print(f"{'Delta real':>10} | {'instante':>9} | {'media est. [us]':>15} | {'desvio [us]':>11} | {'erro abs. med. [us]':>19}")
    for delta_us in DELTAS_US:
        sub = df[df.delta_true_us == delta_us]
        for T in INSTANTES_S:
            col = sub[f'est_us_t{int(T)}']
            erro = np.abs(col - delta_us)
            print(f"{delta_us:10.0f} | {'+%ds' % T:>9} | {col.mean():15.2f} | {col.std():11.2f} | {erro.median():19.2f}")

    print(f"\nLinha de base ingenua (diferenca de medias de y, sem modelo):")
    print(f"{'Delta real':>10} | {'media [us]':>10} | {'desvio [us]':>11}")
    for delta_us in DELTAS_US:
        sub = df[df.delta_true_us == delta_us]
        print(f"{delta_us:10.0f} | {sub.ingenuo_us.mean():10.2f} | {sub.ingenuo_us.std():11.2f}")
    print("\n[OK] degrau_rota_resultados.csv salvo.")