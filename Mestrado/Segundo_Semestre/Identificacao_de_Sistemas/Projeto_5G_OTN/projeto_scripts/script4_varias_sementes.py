"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 4: Pipeline completo em varias sementes (robustez dos resultados)
==============================================================================

MOTIVO
    O Script 2b mostrou que, com a semente 42, o a1 do ARX e um caso atipico
    (um episodio de trafego alto perto de t = 22 s). Para nao depender de uma
    unica realizacao, este script repete o pipeline em N_SEEDS rodadas
    independentes da planta do Script 1 (cada uma com falha em t = 150 s) e
    mostra a DISTRIBUICAO dos resultados. A semente 42 aparece como caso
    ilustrativo.

PIPELINE POR SEMENTE (mesma logica dos Scripts 2 e 3, convencao das aulas:
    y(k) = -a1 y(k-1) + b1 u(k) + e(k))
    1. Identificacao na janela t <= 100 s (MQ). Ordem por AIC com a regra
       "modelo mais simples dentro de 2 unidades do menor AIC".
    2. Modelo fixo ARX(1,1,0) (como no projeto): sigma^2 do residuo em 100-150 s.
    3. Kalman de estado (Q = sigma^2, R = precisao do sensor), inovacao e
       estatistica NIS em janela de 5 s; limiar = 1,2 x maximo em t <= 150 s.
    4. Falsos alarmes numa rodada SAUDAVEL independente (outra semente) com o
       mesmo limiar; latencia de deteccao apos a falha.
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
import script1_simulacao_fila as sim

N_SEEDS   = 100
SEED0     = 2000
SEMENTE_ILUSTRATIVA = 42
T_EST, T_VAL, T_FALHA = 100.0, 150.0, 150.0
R_MED     = 0.01**2
JANELA_S  = 5.0
FATOR     = 1.2
FATORES_TESTE = [1.2, 1.5, 2.0, 3.0, 4.0]
ORDEM_MAX = 3
NK_LISTA  = [0, 1]
DELTA_AIC = 2.0


def regs(y, u, na, nb, nk):
    k0 = max(na, nb + nk - 1)
    N = len(y)
    cols = [-y[k0 - i:N - i] for i in range(1, na + 1)] + \
           [u[k0 - nk - j:N - nk - j] for j in range(nb)]
    return np.column_stack(cols), y[k0:], k0


def escolher_ordem(y, u):
    cand = []
    for na in range(0, ORDEM_MAX + 1):
        for nb in range(1, ORDEM_MAX + 1):
            for nk in NK_LISTA:
                P, Y, _ = regs(y, u, na, nb, nk)
                th = np.linalg.lstsq(P, Y, rcond=None)[0]
                s2 = np.mean((Y - P @ th) ** 2)
                p = na + nb
                cand.append((len(Y) * np.log(s2) + 2 * p, p, (na, nb, nk)))
    amin = min(c[0] for c in cand)
    el = sorted([c for c in cand if c[0] <= amin + DELTA_AIC], key=lambda c: (c[1], c[0]))
    return el[0][2]


def kalman_inovacao(y, u, a1, b1, Q, R):
    """Kalman escalar do modelo ARX(1,1,0): x- = -a1 x+ + b1 u(k)."""
    N = len(y)
    xp, Pp = y[0], R
    inov = np.full(N, np.nan); S_ = np.full(N, np.nan)
    for k in range(1, N):
        xm = -a1 * xp + b1 * u[k]
        Pm = a1 * a1 * Pp + Q
        S = Pm + R
        K = Pm / S
        nu = y[k] - xm
        xp = xm + K * nu
        Pp = Pm - K * Pm
        inov[k], S_[k] = nu, S
    return inov, S_


def analisar(i):
    seed = SEED0 + i if i >= 0 else SEMENTE_ILUSTRATIVA
    d = sim.simular(seed, com_falha=True)
    ds = sim.simular(seed + 100000, com_falha=False)
    t = d['tempo_s'].values
    out = {'semente': seed}
    mu, my = d['trafego_u'][t <= T_EST].mean(), d['atraso_y'][t <= T_EST].mean()
    u = d['trafego_u'].values - mu; y = d['atraso_y'].values - my
    us = ds['trafego_u'].values - mu; ys = ds['atraso_y'].values - my
    e = t <= T_EST
    out['ordem'] = escolher_ordem(y[e], u[e])
    P, Y, _ = regs(y[e], u[e], 1, 1, 0)
    th = np.linalg.lstsq(P, Y, rcond=None)[0]
    out['a1'], out['b1'] = th
    P0, Y0, _ = regs(y[e], u[e], 0, 1, 0)
    out['b_estatico'] = np.linalg.lstsq(P0, Y0, rcond=None)[0][0]
    v = (t > T_EST) & (t <= T_VAL)
    Pv, Yv, k0 = regs(y[t <= T_VAL], u[t <= T_VAL], 1, 1, 0)
    tv = t[t <= T_VAL][k0:]
    rv = (Yv - Pv @ th)[tv > T_EST]
    out['sigma2_val'] = rv.var()
    out['ac1_val'] = float((rv - rv.mean())[1:] @ (rv - rv.mean())[:-1] / ((rv - rv.mean()) @ (rv - rv.mean())))
    Q = out['sigma2_val']
    W = int(round(JANELA_S / (t[1] - t[0])))
    inov, S = kalman_inovacao(y, u, th[0], th[1], Q, R_MED)
    stat = pd.Series(inov**2 / S).rolling(W, min_periods=W).mean().values
    thr = FATOR * np.nanmax(stat[t <= T_VAL])
    out['limiar'] = thr
    idx = np.where((stat > thr) & (t > T_FALHA))[0]
    out['latencia_s'] = (t[idx[0]] - T_FALHA) if len(idx) else np.nan
    out['stat_pos_min'] = np.nanmin(stat[t > T_FALHA + JANELA_S])
    inov_s, S_s = kalman_inovacao(ys, us, th[0], th[1], Q, R_MED)
    stat_s = pd.Series(inov_s**2 / S_s).rolling(W, min_periods=W).mean().values
    al = (stat_s[~np.isnan(stat_s)] > thr).astype(int)
    out['falsos_alarmes'] = int(np.sum(np.diff(np.r_[0, al]) == 1))
    out['frac_alarme_saudavel'] = float(al.mean())
    # varredura do fator do limiar (limiar = f x maximo da estatistica em t <= 150 s)
    mx = np.nanmax(stat[t <= T_VAL])
    for f in FATORES_TESTE:
        thr_f = f * mx
        idf = np.where((stat > thr_f) & (t > T_FALHA))[0]
        out[f'lat_{f}'] = (t[idf[0]] - T_FALHA) if len(idf) else np.nan
        al_f = (stat_s[~np.isnan(stat_s)] > thr_f).astype(int)
        out[f'fa_{f}'] = int(np.sum(np.diff(np.r_[0, al_f]) == 1))
    return out


if __name__ == '__main__':
    rows = [analisar(i) for i in range(N_SEEDS)]
    ilus = analisar(-1)
    df = pd.DataFrame(rows)
    df.to_csv(f'resultados_varias_sementes{SUF}.csv', index=False)

    n = len(df)
    print(f"Pipeline em {n} sementes independentes (cada uma com falha em t = {T_FALHA:.0f} s)\n")
    print("Identificacao (janela t <= 100 s):")
    print(f"   a1 (MQ): mediana = {df.a1.median():+.3f} | IQR = [{df.a1.quantile(.25):+.3f}, "
          f"{df.a1.quantile(.75):+.3f}] | min/max = [{df.a1.min():+.3f}, {df.a1.max():+.3f}]")
    print(f"   b1 (MQ): mediana = {df.b1.median():.3f} | IQR = [{df.b1.quantile(.25):.3f}, "
          f"{df.b1.quantile(.75):.3f}]")
    print(f"   semente {SEMENTE_ILUSTRATIVA}: a1 = {ilus['a1']:+.3f} (percentil "
          f"{100*(df.a1 < ilus['a1']).mean():.0f}% da distribuicao) | b1 = {ilus['b1']:.3f}")
    print("   Ordem escolhida por AIC (regra do modelo mais simples):")
    cont = df['ordem'].astype(str).value_counts()
    for o, c in cont.head(6).items():
        print(f"      (na,nb,nk) = {o}: {c}/{n}")
    print(f"   autocorrelacao do residuo (lag 1, validacao): mediana = {df.ac1_val.median():+.3f} "
          f"| fora de +/-0,088: {100*(df.ac1_val.abs() > 0.088).mean():.0f}% das sementes")
    print("\nDeteccao de falhas:")
    det = df.latencia_s.notna()
    print(f"   falha detectada em {det.sum()}/{n} sementes")
    print(f"   latencia [s]: mediana = {df.latencia_s.median():.2f} | p90 = "
          f"{df.latencia_s.quantile(.9):.2f} | max = {df.latencia_s.max():.2f}")
    print(f"   rodada saudavel independente: {int((df.falsos_alarmes == 0).sum())}/{n} sementes "
          f"sem nenhum falso alarme | total de eventos = {int(df.falsos_alarmes.sum())}")
    print(f"   estatistica minima apos a falha / limiar: mediana = "
          f"{(df.stat_pos_min / df.limiar).median():.1f}x (>1 = alarme sustentado)")
    print(f"   semente {SEMENTE_ILUSTRATIVA}: latencia = {ilus['latencia_s']:.2f} s | falsos alarmes = "
          f"{ilus['falsos_alarmes']} | limiar = {ilus['limiar']:.1f} "
          f"(mediana das sementes = {df.limiar.median():.1f})")

    print("\n   Varredura do fator do limiar (limiar = fator x maximo saudavel em t <= 150 s):")
    print("   fator | sementes sem falso alarme | eventos de falso alarme (total) | detectadas | latencia mediana [s] | p90 [s]")
    for f in FATORES_TESTE:
        print(f"   {f:5.1f} | {int((df[f'fa_{f}'] == 0).sum()):13d}/{n}             | {int(df[f'fa_{f}'].sum()):14d}"
              f"                  | {int(df[f'lat_{f}'].notna().sum()):6d}/{n} | {df[f'lat_{f}'].median():18.2f} | {df[f'lat_{f}'].quantile(.9):.2f}")

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    ax = ax.ravel()
    ax[0].hist(df.a1, bins=20, color='tab:blue'); ax[0].axvline(ilus['a1'], color='red', lw=2)
    ax[0].set_title('a1 (MQ) por semente\n(vermelho = semente 42)')
    ax[1].hist(df.b1, bins=20, color='tab:blue'); ax[1].axvline(ilus['b1'], color='red', lw=2)
    ax[1].set_title('b1 (MQ) por semente')
    ax[2].bar(cont.index.astype(str), cont.values, color='tab:green')
    ax[2].set_title('Ordem (na,nb,nk) escolhida por AIC'); ax[2].tick_params(axis='x', rotation=45)
    ax[3].hist(df.latencia_s.dropna(), bins=20, color='tab:purple')
    ax[3].axvline(ilus['latencia_s'], color='red', lw=2)
    ax[3].set_title('Latencia de deteccao [s]'); ax[3].set_xlabel('s')
    ax[4].hist(df.limiar, bins=20, color='tab:orange'); ax[4].axvline(ilus['limiar'], color='red', lw=2)
    ax[4].set_title('Limiar empirico por semente')
    ax[5].bar(['sem falso alarme', 'com falso alarme'],
              [int((df.falsos_alarmes == 0).sum()), int((df.falsos_alarmes > 0).sum())],
              color=['tab:green', 'tab:red'])
    ax[5].set_title('Rodada saudavel independente')
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.suptitle(f'Script 4: pipeline em {n} sementes (vermelho = semente 42)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f'grafico_varias_sementes{SUF}.png', dpi=130, bbox_inches='tight')
    print(f"\n[OK] 'grafico_varias_sementes{SUF}.png' e 'resultados_varias_sementes{SUF}.csv' salvos.")
