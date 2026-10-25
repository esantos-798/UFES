"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
Tema: Predicao de Atraso e Deteccao de Falhas em Redes 5G/OTN

SCRIPT 3 de 3: Forecasting (Filtro de Kalman) + Deteccao de Falhas
==============================================================================

CONTEXTO:
    Com o modelo ARX identificado pelo RLS (Script 2), agora temos uma
    equacao que descreve a dinamica da fila. Usaremos o Filtro de Kalman
    para duas finalidades:

    1. FORECASTING: Prever o atraso N passos a frente para que a
       orquestracao 5G possa agir ANTES que o limite URLLC seja violado.

    2. DETECCAO DE FALHAS: Monitorar a variancia do residuo em uma janela
       deslizante. Quando a variancia exceder um limiar estatistico
       (definido no periodo estavel), o sistema emite um ALARME.

FILTRO DE KALMAN (modelo escalar - 1 estado):
    Equacao de Estado (Predicao):
        x_pred[k]  = a1 * x[k-1] + b1 * u[k-1]   <- usa o modelo ARX do RLS
        P_pred[k]  = a1^2 * P[k-1] + Q             <- propaga a incerteza

    Equacao de Observacao (Atualizacao/Correcao):
        r[k]   = y[k] - x_pred[k]                  <- inovacao (residuo)
        S[k]   = P_pred[k] + R                     <- variancia da inovacao
        K[k]   = P_pred[k] / S[k]                  <- ganho de Kalman
        x[k]   = x_pred[k] + K[k] * r[k]          <- estado atualizado
        P[k]   = (1 - K[k]) * P_pred[k]            <- covariancia atualizada

    onde:
        Q = variancia do ruido de processo (dinamica nao modelada da fila)
        R = variancia do ruido de medicao  (imprecisao da gerencia NETCONF)

DETECCAO DE FALHAS (Variancia Deslizante):
    sigma_base^2 = variancia do residuo no periodo estavel (t < 20s)
    sigma_win^2  = variancia do residuo em uma janela de W amostras recentes

    ALARME se: sigma_win^2 > LIMIAR * sigma_base^2

    Este e um detector CUSUM simplificado - classico em Identificacao de
    Sistemas para deteccao de mudancas abruptas nos parametros do processo.

FORECASTING N passos a frente:
    Aplicamos a equacao de estado N vezes consecutivas a partir do instante
    atual, sem atualizar com observacoes (predicao em malha aberta):

    x_pred[k+1] = a1 * x[k] + b1 * u[k]
    x_pred[k+2] = a1 * x_pred[k+1] + b1 * u[k+1]  (u futuro = media)
    ...
    x_pred[k+N] = ...

==============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# 1. CARREGAR DADOS E PARAMETROS DO SCRIPT 2
# =============================================================================

df = pd.read_csv('dados_rls.csv')

t          = df['tempo_s'].values
u          = df['trafego_u'].values
y          = df['atraso_y'].values
a1_hist    = df['a1_estimado'].values
b1_hist    = df['b1_estimado'].values
N          = len(t)
TS         = t[1] - t[0]

INSTANTE_FALHA = 30.0
LIMITE_URLLC   = 1.0    # ms - SLA critico para servicos URLLC

# Parametros ARX convergidos no periodo estavel (media dos ultimos 10s antes da falha)
idx_estavel = (t >= 10.0) & (t < INSTANTE_FALHA)
A1 = np.mean(a1_hist[idx_estavel])
B1 = np.mean(b1_hist[idx_estavel])

print(f"Dados carregados: {N} amostras | Ts = {TS*1000:.0f} ms")
print(f"Parametros ARX (periodo estavel):")
print(f"  a1 = {A1:.4f} | b1 = {B1:.6f}")

# =============================================================================
# 2. PARAMETROS DO FILTRO DE KALMAN
# =============================================================================

# Ruido de processo Q: captura dinamicas da fila nao explicadas pelo ARX
# (ex: rafadas de pacotes nao previstas pelo modelo linear)
# Estimado como a variancia do residuo no periodo estavel
residuo_base = df['residuo'].values[idx_estavel]
Q = np.var(residuo_base) * 0.1   # 10% da variancia do residuo estavel

# Ruido de medicao R: imprecisao da leitura NETCONF
# Usamos a variancia do ruido que adicionamos no Script 1 (~0.05^2 ms^2)
R = 0.05 ** 2

print(f"\nParametros do Filtro de Kalman:")
print(f"  Q (ruido de processo)  = {Q:.6f}")
print(f"  R (ruido de medicao)   = {R:.6f}")

# =============================================================================
# 3. PARAMETROS DA DETECCAO DE FALHAS
# =============================================================================

# Janela deslizante para calcular variancia do residuo em tempo real
JANELA_DETECCAO = int(1.0 / TS)    # 1 segundo de janela = 100 amostras

# Limiar: quantas vezes a variancia pode superar a baseline antes de alarmar
# 5.0 = alarma quando a variancia e 5x maior que o normal (ajustavel)
LIMIAR_VARIANCIA = 5.0

# Variancia de referencia (baseline) calculada no periodo estavel
sigma2_base = np.var(residuo_base)

# Horizonte de forecasting: quantos passos a frente vamos prever
N_FORECAST = int(0.5 / TS)    # Preve 500ms a frente = 50 amostras

print(f"\nParametros da Deteccao de Falhas:")
print(f"  Janela de deteccao   = {JANELA_DETECCAO} amostras ({JANELA_DETECCAO*TS*1000:.0f} ms)")
print(f"  Limiar de variancia  = {LIMIAR_VARIANCIA}x a baseline")
print(f"  Variancia baseline   = {sigma2_base:.6f} ms^2")
print(f"  Horizonte forecast   = {N_FORECAST} amostras ({N_FORECAST*TS*1000:.0f} ms)")

# =============================================================================
# 4. FILTRO DE KALMAN + DETECCAO DE FALHAS (loop principal)
# =============================================================================

# Inicializacao
x_kal   = 0.0          # Estado inicial: atraso = 0
P_kal   = 1.0          # Covariancia inicial (alta incerteza)

# Historicos
hist_x_pred      = np.zeros(N)    # Predicao 1-passo Kalman
hist_x_atualiz   = np.zeros(N)    # Estado atualizado Kalman
hist_residuo_kal  = np.zeros(N)   # Inovacao do Kalman
hist_variancia    = np.zeros(N)   # Variancia deslizante do residuo
hist_alarme       = np.zeros(N)   # 0 = normal | 1 = ALARME
hist_forecast     = np.full(N, np.nan)  # Forecast N-passos (so no final)

instante_alarme   = None          # Guarda o instante do primeiro alarme

print("\nExecutando Filtro de Kalman e Deteccao de Falhas...")

for k in range(1, N):

    # ------------------------------------------------------------------
    # ETAPA 1: PREDICAO (usa o modelo ARX identificado)
    # ------------------------------------------------------------------
    x_pred = A1 * x_kal + B1 * u[k-1]
    P_pred = A1**2 * P_kal + Q

    hist_x_pred[k] = x_pred

    # ------------------------------------------------------------------
    # ETAPA 2: INOVACAO (residuo do Kalman)
    # ------------------------------------------------------------------
    r_kal = y[k] - x_pred
    hist_residuo_kal[k] = r_kal

    # ------------------------------------------------------------------
    # ETAPA 3: ATUALIZACAO (corrige com a observacao real)
    # ------------------------------------------------------------------
    S   = P_pred + R                     # Variancia da inovacao
    K   = P_pred / S                     # Ganho de Kalman
    x_kal = x_pred + K * r_kal          # Estado atualizado
    P_kal = (1 - K) * P_pred            # Covariancia atualizada

    hist_x_atualiz[k] = x_kal

    # ------------------------------------------------------------------
    # ETAPA 4: DETECCAO DE FALHAS (variancia deslizante do residuo)
    # ------------------------------------------------------------------
    if k >= JANELA_DETECCAO:
        janela = hist_residuo_kal[k - JANELA_DETECCAO : k]
        sigma2_win = np.var(janela)
        hist_variancia[k] = sigma2_win

        # ALARME: variancia atual excede o limiar
        if sigma2_win > LIMIAR_VARIANCIA * sigma2_base:
            hist_alarme[k] = 1
            if instante_alarme is None:
                instante_alarme = t[k]

# ------------------------------------------------------------------
# FORECASTING: calcula predicao de 500ms a frente em pontos selecionados
# Fazemos isso apenas em alguns instantes para nao poluir o grafico
# Mostramos: 5s antes da falha, no instante da falha, e 5s depois
# ------------------------------------------------------------------
instantes_forecast = [
    INSTANTE_FALHA - 5.0,   # 5s antes: previsao "tranquila"
    INSTANTE_FALHA - 0.5,   # 500ms antes: previsao ainda normal
    INSTANTE_FALHA + 0.0,   # Exato instante da falha
]

# Para plotar, salvamos os vetores de forecast separados
forecasts = []
for t_fc in instantes_forecast:
    idx_fc = np.argmin(np.abs(t - t_fc))
    x_fc = hist_x_atualiz[idx_fc]
    u_media = np.mean(u[idx_estavel])   # Usa o trafego medio como previsao
    traj = [x_fc]
    for _ in range(N_FORECAST):
        x_fc = A1 * x_fc + B1 * u_media
        x_fc = max(0, x_fc)
        traj.append(x_fc)
    t_traj = t[idx_fc] + np.arange(N_FORECAST + 1) * TS
    forecasts.append((t_traj, np.array(traj), t[idx_fc]))

# =============================================================================
# 5. RESULTADOS NO CONSOLE
# =============================================================================

print(f"\n--- RESULTADOS ---")
print(f"Falha simulada em:       t = {INSTANTE_FALHA:.1f} s")
if instante_alarme is not None:
    delta = instante_alarme - INSTANTE_FALHA
    print(f"Alarme disparado em:     t = {instante_alarme:.3f} s")
    print(f"Tempo de deteccao:       {delta*1000:.1f} ms apos a falha")
else:
    print("Nenhum alarme foi disparado (ajuste o LIMIAR_VARIANCIA)")

n_alarmes = int(np.sum(hist_alarme))
print(f"Total de amostras em alarme: {n_alarmes} ({n_alarmes/N*100:.1f}% do tempo)")

# =============================================================================
# 6. GRAFICOS FINAIS
# =============================================================================

fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
fig.suptitle('Script 3: Forecasting (Filtro de Kalman) e Deteccao de Falhas\n'
             'Rede 5G/OTN - Identificacao de Sistemas | UFES 2026',
             fontsize=13, fontweight='bold')

# --- Grafico 1: Atraso real vs Kalman vs Forecasting ---
ax1 = axes[0]
ax1.plot(t, y,              color='steelblue',  linewidth=0.6, alpha=0.6,
         label='Atraso real y[k] (medido)')
ax1.plot(t, hist_x_atualiz, color='darkorange', linewidth=1.2, alpha=0.9,
         label='Estado Kalman (estimacao)')
ax1.axhline(LIMITE_URLLC, color='red', linestyle='--', linewidth=1.5,
            label=f'Limite URLLC = {LIMITE_URLLC} ms')

# Plota as trajetorias de forecast
cores_fc  = ['green', 'gold', 'red']
labels_fc = ['Forecast t=25s (normal)',
             'Forecast t=29.5s (pre-falha)',
             'Forecast t=30s  (falha!)']
for (t_traj, y_traj, t_ini), cor, lbl in zip(forecasts, cores_fc, labels_fc):
    mask = t_traj <= t_ini + N_FORECAST * TS + 0.1
    ax1.plot(t_traj[mask], y_traj[mask], color=cor, linewidth=2.0,
             linestyle='-', alpha=0.85, label=lbl)
    ax1.plot(t_ini, y_traj[0], 'o', color=cor, markersize=6)

ax1.axvline(INSTANTE_FALHA, color='red', linestyle=':', linewidth=1.5)
if instante_alarme:
    ax1.axvline(instante_alarme, color='darkred', linestyle='-.',
                linewidth=1.2, label=f'Alarme em t={instante_alarme:.2f}s')
ax1.axvspan(INSTANTE_FALHA, t[-1], alpha=0.05, color='red')
ax1.set_ylabel('Atraso [ms]')
ax1.set_title('Atraso Real | Estado Kalman | Forecasting 500ms a Frente')
ax1.legend(fontsize=7, loc='upper left', ncol=2)
ax1.grid(True, alpha=0.4)

# --- Grafico 2: Inovacao (residuo do Kalman) ---
ax2 = axes[1]
ax2.plot(t, hist_residuo_kal, color='gray', linewidth=0.6, alpha=0.8,
         label='Inovacao r[k] = y[k] - x_pred[k]')
ax2.axhline(0, color='black', linewidth=0.8)
ax2.axvline(INSTANTE_FALHA, color='red', linestyle=':', linewidth=1.5,
            label='Falha no enlace OTN')
if instante_alarme:
    ax2.axvline(instante_alarme, color='darkred', linestyle='-.',
                linewidth=1.2, label=f'Alarme')
ax2.axvspan(INSTANTE_FALHA, t[-1], alpha=0.05, color='red')
ax2.set_ylabel('Inovacao [ms]')
ax2.set_title('Inovacao do Filtro de Kalman (Residuo)')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.4)

# --- Grafico 3: Variancia deslizante (o "sensor" de falha) ---
ax3 = axes[2]
ax3.plot(t, hist_variancia,  color='purple', linewidth=1.2,
         label='Variancia deslizante do residuo (1s)')
ax3.axhline(LIMIAR_VARIANCIA * sigma2_base,
            color='red', linestyle='--', linewidth=1.5,
            label=f'Limiar = {LIMIAR_VARIANCIA}x baseline '
                  f'({LIMIAR_VARIANCIA*sigma2_base:.4f} ms^2)')
ax3.axhline(sigma2_base, color='green', linestyle='--', linewidth=1.0,
            label=f'Baseline (sigma^2 = {sigma2_base:.4f} ms^2)')
ax3.axvline(INSTANTE_FALHA, color='red', linestyle=':', linewidth=1.5)
if instante_alarme:
    ax3.axvline(instante_alarme, color='darkred', linestyle='-.',
                linewidth=1.2, label=f'Alarme em t={instante_alarme:.2f}s')
ax3.axvspan(INSTANTE_FALHA, t[-1], alpha=0.05, color='red')
ax3.set_ylabel('Variancia [ms^2]')
ax3.set_title('Variancia Deslizante do Residuo (Detector de Falhas CUSUM)')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.4)

# --- Grafico 4: Status do alarme (0/1) ---
ax4 = axes[3]
ax4.fill_between(t, hist_alarme, color='red', alpha=0.7, step='post',
                 label='ALARME ATIVO')
ax4.fill_between(t, 1 - hist_alarme, color='green', alpha=0.3, step='post',
                 label='Operacao normal')
ax4.axvline(INSTANTE_FALHA, color='red',    linestyle=':', linewidth=1.5,
            label='Falha real')
if instante_alarme:
    ax4.axvline(instante_alarme, color='darkred', linestyle='-.',
                linewidth=1.2,
                label=f'Deteccao em t={instante_alarme:.2f}s '
                      f'(+{(instante_alarme-INSTANTE_FALHA)*1000:.0f}ms)')
ax4.set_ylim(-0.05, 1.15)
ax4.set_ylabel('Status')
ax4.set_xlabel('Tempo [s]')
ax4.set_title('Alarme de Deteccao de Falha (0 = Normal | 1 = ALARME)')
ax4.legend(fontsize=8, loc='upper left')
ax4.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('grafico_kalman_deteccao.png', dpi=150, bbox_inches='tight')
print("[OK] Grafico salvo em 'grafico_kalman_deteccao.png'")

# =============================================================================
# 7. SUMARIO FINAL (material para o artigo)
# =============================================================================

print("\n" + "="*60)
print("SUMARIO - Material para o Artigo")
print("="*60)
print(f"Modelo ARX identificado:  y[k] = {A1:.4f}*y[k-1] + {B1:.6f}*u[k-1]")
print(f"Ruido de processo  Q    = {Q:.6f} ms^2")
print(f"Ruido de medicao   R    = {R:.6f} ms^2")
print(f"Variancia baseline      = {sigma2_base:.6f} ms^2")
print(f"Limiar de deteccao      = {LIMIAR_VARIANCIA*sigma2_base:.4f} ms^2")
if instante_alarme:
    print(f"Falha ocorreu em        t = {INSTANTE_FALHA:.1f} s")
    print(f"Falha detectada em      t = {instante_alarme:.3f} s")
    print(f"Latencia de deteccao    = {(instante_alarme-INSTANTE_FALHA)*1000:.1f} ms")
print("="*60)
