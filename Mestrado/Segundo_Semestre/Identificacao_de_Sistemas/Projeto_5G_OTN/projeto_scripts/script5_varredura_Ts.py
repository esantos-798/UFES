"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 5: Efeito do periodo de amostragem (Ts) na identificacao e na deteccao
==============================================================================

MOTIVO
    O Script 4 mostrou que, com Ts = 100 ms, o atraso e funcao quase estatica
    do trafego (a1 ~ 0; ordem (0,1,0) escolhida em 90% das sementes). A escolha
    do periodo de amostragem faz parte do planejamento da identificacao
    (ementa 5.1). Aqui repetimos o pipeline do Script 4 para varios Ts, com as
    mesmas N_SEEDS sementes, e vemos onde a memoria do sistema aparece.

    A planta (Script 1) e simulada com passo fino de 1 ms; o polling (Ts) apenas
    muda como y (atraso medio no intervalo) e u (taxa media no intervalo) sao
    observados.

    Convencao das aulas: y(k) = -a1 y(k-1) + b1 u(k) + e(k). O polo do modelo e
    z = -a1; a constante de tempo equivalente e tau = -Ts / ln(-a1) se -a1 > 0.
==============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import script1_simulacao_fila as sim
import script4_varias_sementes as s4

TS_LISTA = [0.010, 0.020, 0.050, 0.100, 0.200, 0.500]
N_SEEDS  = 40
FATOR_DET = 4.0          # fator do limiar usado para latencia/falsos alarmes

linhas = []
for ts in TS_LISTA:
    sim.TS = ts
    rows = [s4.analisar(i) for i in range(N_SEEDS)]
    df = pd.DataFrame(rows)
    df['Ts'] = ts
    linhas.append(df)
res = pd.concat(linhas, ignore_index=True)
res.to_csv('resultados_varredura_Ts.csv', index=False)

print(f"Varredura de Ts ({N_SEEDS} sementes por Ts; janela de estimacao 100 s)\n")
print(" Ts [ms] | N amostras | a1 mediana [IQR]          | polo -a1 | tau [s] | "
      "ordem (0,1,0) | ordem com na>=1 | b1 mediana")
for ts in TS_LISTA:
    d = res[res.Ts == ts]
    a1 = d.a1
    polo = -a1.median()
    tau = -ts / np.log(polo) if polo > 0 else np.nan
    n0 = int((d['ordem'].astype(str) == '(0, 1, 0)').sum())
    print(f" {ts*1000:7.0f} | {int(100/ts):10d} | {a1.median():+.3f} [{a1.quantile(.25):+.3f}, "
          f"{a1.quantile(.75):+.3f}] | {polo:+.3f}   | {tau:7.3f} | "
          f"{n0:6d}/{N_SEEDS}      | {N_SEEDS - n0:7d}/{N_SEEDS}       | {d.b1.median():.3f}")

print(f"\nDeteccao (limiar = {FATOR_DET:g} x maximo saudavel; janela de 5 s):")
print(" Ts [ms] | detectadas | latencia mediana [s] | p90 [s] | sementes sem falso alarme | eventos de falso alarme")
for ts in TS_LISTA:
    d = res[res.Ts == ts]
    print(f" {ts*1000:7.0f} | {int(d[f'lat_{FATOR_DET}'].notna().sum()):6d}/{N_SEEDS}  | "
          f"{d[f'lat_{FATOR_DET}'].median():17.2f}    | {d[f'lat_{FATOR_DET}'].quantile(.9):6.2f}  | "
          f"{int((d[f'fa_{FATOR_DET}'] == 0).sum()):13d}/{N_SEEDS}          | {int(d[f'fa_{FATOR_DET}'].sum())}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
x = np.array(TS_LISTA) * 1000
med = [res[res.Ts == ts].a1.median() for ts in TS_LISTA]
q1 = [res[res.Ts == ts].a1.quantile(.25) for ts in TS_LISTA]
q3 = [res[res.Ts == ts].a1.quantile(.75) for ts in TS_LISTA]
ax[0].semilogx(x, med, 'o-'); ax[0].fill_between(x, q1, q3, alpha=0.25)
ax[0].axhline(0, color='k', lw=0.6); ax[0].set_xlabel('Ts [ms]')
ax[0].set_title('a1 (MQ): mediana e IQR'); ax[0].grid(True, alpha=0.4, which='both')
frac = [1 - (res[res.Ts == ts]['ordem'].astype(str) == '(0, 1, 0)').mean() for ts in TS_LISTA]
ax[1].semilogx(x, frac, 's-', color='tab:green'); ax[1].set_ylim(0, 1.02)
ax[1].set_xlabel('Ts [ms]'); ax[1].set_title('Fracao das sementes em que o AIC escolhe\nmodelo dinamico (na >= 1 ou nb > 1)')
ax[1].grid(True, alpha=0.4, which='both')
lat = [res[res.Ts == ts][f'lat_{FATOR_DET}'].median() for ts in TS_LISTA]
p90 = [res[res.Ts == ts][f'lat_{FATOR_DET}'].quantile(.9) for ts in TS_LISTA]
ax[2].semilogx(x, lat, 'o-', color='tab:purple', label='mediana')
ax[2].semilogx(x, p90, '^--', color='tab:purple', alpha=0.6, label='p90')
ax[2].set_xlabel('Ts [ms]'); ax[2].set_ylabel('s'); ax[2].legend()
ax[2].set_title(f'Latencia de deteccao (fator {FATOR_DET:g})'); ax[2].grid(True, alpha=0.4, which='both')
fig.suptitle('Script 5: efeito do periodo de amostragem', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('grafico_varredura_Ts.png', dpi=130, bbox_inches='tight')
print("\n[OK] 'grafico_varredura_Ts.png' e 'resultados_varredura_Ts.csv' salvos.")
