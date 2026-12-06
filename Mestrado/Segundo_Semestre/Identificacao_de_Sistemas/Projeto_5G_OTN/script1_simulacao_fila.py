"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
Tema: Predicao de Atraso e Deteccao de Falhas em Redes 5G/OTN

SCRIPT 1 de 3: Simulacao da planta (geracao de dados)
==============================================================================

PAPEL DESTE SCRIPT
    Aqui construimos a "planta" que, para os Scripts 2 e 3, e uma CAIXA PRETA.
    Os Scripts 2 e 3 so enxergam duas series medidas:

        u[k] = taxa media de trafego no intervalo k   [Gbps]   (ENTRADA)
        y[k] = atraso medio de enfileiramento em k    [ms]     (SAIDA)

    Nada do que esta dentro da planta (capacidade, buffer, regra da fila)
    e usado na identificacao. As colunas 'ref_*' do CSV existem apenas para
    plotar/avaliar (ex.: instante real da falha) e NUNCA entram nos modelos.

O QUE MUDOU EM RELACAO A VERSAO ANTERIOR
    1. Fila fluida simulada em passo fino (DT = 1 ms) e observada por
       "polling" mais lento (TS = 100 ms), como numa gerencia real
       (contadores de bytes e ocupacao media de fila por intervalo).
    2. Regime de operacao INFORMATIVO: utilizacao ~0,85 no estado normal.
       Antes, y ficava ~0 por 30 s e nao havia informacao para identificar.
    3. Trafego com componente lenta (variacao de carga, correlacionada)
       + microrajadas rapidas (e o que forma a fila em escala de ms).
    4. Falha = perda de capacidade (degrau ou rampa); a utilizacao sobe
       para ~0,94 e o atraso medio se aproxima/ultrapassa o SLA de 1 ms.
    5. Alem do arquivo com falha, gera um arquivo SAUDAVEL (sem falha, outra
       semente) para medir taxa de falso alarme no Script 3.

DEPENDENCIAS:  pip install numpy matplotlib pandas
==============================================================================
"""

import sys, os
TS_MS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get('TS_MS', 100))   # periodo de polling [ms]
SUF = f'_Ts{TS_MS}ms'     # sufixo dos arquivos do cenario
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# PARAMETROS (altere para experimentar)
# =============================================================================

# --- Tempo ---
TS          = TS_MS / 1000.0   # Periodo de polling da gerencia [s] (argumento: ms; padrao 100)
DT          = 0.001     # Passo interno da planta [s] (mais fino que TS)
T_TOTAL     = 300.0     # Duracao total [s]
T_FALHA     = 150.0     # Instante da falha [s]
TIPO_FALHA  = 'degrau'  # 'degrau' ou 'rampa'
T_RAMPA     = 30.0      # Duracao da rampa de degradacao [s] (se 'rampa')

# --- Planta (escondida do identificador) ---
C_NORMAL    = 10.0      # Capacidade normal   [Gbps]
C_FALHA     = 9.0       # Capacidade pos-falha [Gbps]

# --- Trafego ---
TRAF_MEDIO  = 8.2       # Taxa media [Gbps]  (utilizacao normal ~ 0,82)
SIGMA_LENTO = 0.25      # Desvio da componente lenta (carga) [Gbps]
TAU_LENTO   = 2.0       # Correlacao temporal da componente lenta [s]
SIGMA_RAPIDO = 3.0      # Microrajadas por passo DT [Gbps]

# --- Medicao ---
RUIDO_Y_STD = 0.01      # Ruido de medicao do atraso [ms]
RUIDO_U_STD = 0.02      # Ruido de medicao da taxa   [Gbps]

SEMENTE_FALHA    = 42
SEMENTE_SAUDAVEL = 7


# =============================================================================
# SIMULADOR
# =============================================================================

def simular(semente, com_falha=True):
    rng = np.random.default_rng(semente)
    sub = int(round(TS / DT))                  # passos finos por polling
    K = int(round(T_TOTAL / TS))               # numero de amostras
    n_fino = K * sub
    t_fino = np.arange(n_fino) * DT

    # Capacidade (planta escondida)
    C = np.full(n_fino, C_NORMAL)
    if com_falha:
        if TIPO_FALHA == 'degrau':
            C[t_fino >= T_FALHA] = C_FALHA
        else:
            frac = np.clip((t_fino - T_FALHA) / T_RAMPA, 0, 1)
            C = C_NORMAL + (C_FALHA - C_NORMAL) * frac

    # Trafego: AR(1) lento + ruido branco rapido
    phi = np.exp(-DT / TAU_LENTO)
    inov = rng.normal(0, SIGMA_LENTO * np.sqrt(1 - phi**2), n_fino)
    lento = np.zeros(n_fino)
    for n in range(1, n_fino):
        lento[n] = phi * lento[n - 1] + inov[n]
    u_fino = TRAF_MEDIO + lento + rng.normal(0, SIGMA_RAPIDO, n_fino)
    u_fino = np.maximum(u_fino, 0.0)

    # Fila fluida: b[n+1] = max(0, b[n] + (u - C) * DT);  atraso = b / C
    b = np.zeros(n_fino)
    for n in range(1, n_fino):
        b[n] = max(0.0, b[n - 1] + (u_fino[n] - C[n]) * DT)
    atraso_fino = b / C * 1000.0               # [ms]

    # Observacao pela gerencia: medias por intervalo de polling
    u_med = u_fino.reshape(K, sub).mean(axis=1)
    y_med = atraso_fino.reshape(K, sub).mean(axis=1)
    c_ref = C.reshape(K, sub).mean(axis=1)

    u_obs = u_med + rng.normal(0, RUIDO_U_STD, K)
    y_obs = y_med + rng.normal(0, RUIDO_Y_STD, K)

    t = (np.arange(K) + 1) * TS                # amostra k cobre ((k-1)TS, kTS]
    return pd.DataFrame({
        'k': np.arange(K),
        'tempo_s': t,
        'trafego_u': u_obs,          # ENTRADA medida
        'atraso_y': y_obs,           # SAIDA medida
        'ref_capacidade_C': c_ref,   # so para avaliacao/plot
        'ref_atraso_sem_ruido': y_med
    })


if __name__ == '__main__':
    df_falha = simular(SEMENTE_FALHA, com_falha=True)
    df_saudavel = simular(SEMENTE_SAUDAVEL, com_falha=False)
    df_falha.to_csv(f'dados_simulacao{SUF}.csv', index=False)
    df_saudavel.to_csv(f'dados_saudavel{SUF}.csv', index=False)

    t = df_falha['tempo_s'].values
    pre = t <= T_FALHA
    print(f"[OK] 'dados_simulacao{SUF}.csv' (com falha) e 'dados_saudavel{SUF}.csv' salvos.")
    print(f"   Amostras: {len(df_falha)} | Ts = {TS*1000:.0f} ms | "
          f"duracao = {T_TOTAL:.0f} s | falha ({TIPO_FALHA}) em t = {T_FALHA:.0f} s")
    print(f"   Utilizacao media: normal ~ {TRAF_MEDIO/C_NORMAL:.2f} | "
          f"pos-falha ~ {TRAF_MEDIO/C_FALHA:.2f}")
    print(f"   Atraso medio y: antes = {df_falha['atraso_y'][pre].mean():.3f} ms "
          f"| depois = {df_falha['atraso_y'][~pre].mean():.3f} ms (SLA = 1 ms)")

    # --- Graficos ---
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle('Script 1: Dados da planta (caixa-preta) - Rede 5G/OTN',
                 fontsize=13, fontweight='bold')
    ax[0].plot(t, df_falha['trafego_u'], color='steelblue', lw=0.6)
    ax[0].plot(t, df_falha['ref_capacidade_C'], color='green', ls='--', lw=1.2,
               label='Capacidade (ref., escondida da identificacao)')
    ax[0].set_ylabel('Trafego u[k] [Gbps]')
    ax[0].legend(loc='lower left', fontsize=8)
    ax[1].plot(t, df_falha['atraso_y'], color='steelblue', lw=0.6,
               label='Atraso medido y[k]')
    ax[1].axhline(1.0, color='red', ls='--', lw=1.3, label='SLA URLLC = 1 ms')
    ax[1].set_ylabel('Atraso y[k] [ms]')
    ax[1].legend(loc='upper left', fontsize=8)
    ax[2].plot(df_saudavel['tempo_s'], df_saudavel['atraso_y'], color='gray',
               lw=0.6, label='Rodada saudavel (sem falha, outra semente)')
    ax[2].axhline(1.0, color='red', ls='--', lw=1.3)
    ax[2].set_ylabel('Atraso y[k] [ms]')
    ax[2].set_xlabel('Tempo [s]')
    ax[2].legend(loc='upper left', fontsize=8)
    for a in ax:
        a.axvline(T_FALHA, color='red', ls=':', lw=1.5)
        a.grid(True, alpha=0.4)
    ax[0].axvspan(T_FALHA, T_TOTAL, alpha=0.05, color='red')
    ax[1].axvspan(T_FALHA, T_TOTAL, alpha=0.05, color='red')
    plt.tight_layout()
    plt.savefig(f'grafico_simulacao{SUF}.png', dpi=150, bbox_inches='tight')
    print(f"[OK] Grafico salvo em 'grafico_simulacao{SUF}.png'")
