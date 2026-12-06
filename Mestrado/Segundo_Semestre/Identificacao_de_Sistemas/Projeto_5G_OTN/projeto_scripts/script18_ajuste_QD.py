"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 18: Ajuste de Q_D em rodadas separadas do teste (plano B)
==============================================================================

PROTOCOLO
    - Ajuste: seeds 40000-40014, degraus de 10 e 100 us. Escolhe-se Q_D que
      minimiza o erro absoluto mediano em +30 s, pensando nos dois degraus.
    - Teste (feito depois, no script 17 corrigido): seeds 30000-30029, com o
      Q_D escolhido aqui. Os dois conjuntos nao se sobrepoem.
==============================================================================
"""

import numpy as np
import pandas as pd
import script1_simulacao_fila as sim
import script17_degrau_rota as s17

QD_LISTA = [1e-8, 3e-8, 1e-7, 3e-7, 1e-6]
SEEDS_AJUSTE = list(range(40000, 40015))
DELTAS_US = [10.0, 100.0]

rows = []
for seed in SEEDS_AJUSTE:
    t, u, y0 = s17.rodada(seed)
    for dus in DELTAS_US:
        y = y0.copy()
        y[t >= s17.T_EVENTO] += dus / 1000.0
        for qd in QD_LISTA:
            s17.Q_D = qd
            dh = s17.kalman_degrau(t, u, y, s17.th, s17.s2, s17.u_m, s17.y_m)
            idx = np.argmin(np.abs(t - (s17.T_EVENTO + 30.0)))
            rows.append(dict(seed=seed, delta_us=dus, q_d=qd, est_us=dh[idx] * 1000.0))

df = pd.DataFrame(rows)
df['erro_us'] = np.abs(df.est_us - df.delta_us)
resumo = df.groupby(['q_d', 'delta_us']).erro_us.median().unstack()
resumo['soma_medianas'] = resumo.sum(axis=1)
print("Erro absoluto mediano em +30 s (us), conjunto de AJUSTE (seeds 40000-40014):")
print(resumo.to_string(float_format=lambda v: f"{v:.2f}"))
melhor = resumo['soma_medianas'].idxmin()
print(f"\nQ_D escolhido pelo ajuste: {melhor:g}")
df.to_csv('ajuste_QD_resultados.csv', index=False)
