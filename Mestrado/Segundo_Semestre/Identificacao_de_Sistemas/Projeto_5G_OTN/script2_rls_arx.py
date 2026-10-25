"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
Tema: Predicao de Atraso e Deteccao de Falhas em Redes 5G/OTN

SCRIPT 2 de 3: Identificacao ARX (caixa-preta) + RLS com esquecimento
==============================================================================

ABORDAGEM
    A planta e uma CAIXA PRETA: so usamos u[k] (trafego) e y[k] (atraso).
    Nao assumimos ordem, atraso puro nem estrutura interna.

    Janelas de dados (periodo saudavel conhecido = "comissionamento"):
        ESTIMACAO : t <= T_EST           (ajusta o modelo)
        VALIDACAO : T_EST < t <= T_VAL   (testa o modelo, ainda saudavel)
        POS       : t > T_VAL            (contem a falha; nunca usado p/ ajustar)

    ETAPAS
      A. Pre-processamento: remove a media (calculada so na janela de estimacao).
      B. ARX por minimos quadrados em lote para varias ordens (na, nb, nk);
         comparacao por AIC/FPE e por ajuste na validacao; escolhe o modelo
         mais simples dentro de 2 unidades do menor AIC.       [bloco OPCIONAL]
      C. Validacao do modelo escolhido: brancura do residuo e correlacao
         cruzada residuo x entrada.                               [bloco OPCIONAL]
      D. RLS com fator de esquecimento lambda (3 valores comparados).
      E. Salva o modelo congelado (modelo_arx.json) e as series do RLS.

    Blocos marcados OPCIONAL podem ser desligados nas flags abaixo, caso a
    ementa da disciplina nao cubra esses pontos.

MODELO ARX:   y[k] = a1*y[k-1] + ... + a_na*y[k-na]
                   + b1*u[k-nk] + ... + b_nb*u[k-nk-nb+1] + e[k]
    forma vetorial:  y[k] = phi[k]' * theta + e[k]

RLS COM FATOR DE ESQUECIMENTO:
    K[k]     = P[k-1] phi / (lambda + phi' P[k-1] phi)
    theta[k] = theta[k-1] + K[k] * (y[k] - phi' theta[k-1])
    P[k]     = (P[k-1] - K[k] phi' P[k-1]) / lambda
    (+ salvaguarda: se traco(P) > limite, P e reescalada; evita o estouro de P
     quando a excitacao e fraca numa janela curta, tipico com lambda baixo)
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
T_EST   = 100.0        # fim da janela de estimacao [s]
T_VAL   = 150.0        # fim da janela de validacao [s]
T_FALHA = 150.0        # so para marcar nos graficos (nao entra nos modelos)

SELECIONAR_ORDEM = True    # [OPCIONAL] varre ordens e escolhe por AIC
ORDEM_MAX        = 3       # maior na, nb testado
NK_LISTA         = [0, 1]  # atrasos de entrada testados
ORDEM_FIXA       = (1, 1, 0)   # (na, nb, nk) usada se SELECIONAR_ORDEM = False
VALIDAR_RESIDUO  = True    # [OPCIONAL] testes de brancura e correlacao cruzada

LAMBDAS   = [0.95, 0.98, 0.995]   # fatores de esquecimento comparados
LAMBDA_REF = 0.98                 # usado nas colunas salvas

# =============================================================================
# FUNCOES
# =============================================================================

def regressores(y, u, na, nb, nk):
    """Monta Phi (N x p) e alvo Y para ARX(na, nb, nk). Retorna tambem k0."""
    k0 = max(na, nb + nk - 1)
    N = len(y)
    cols = []
    for i in range(1, na + 1):
        cols.append(y[k0 - i:N - i])
    for j in range(nb):
        cols.append(u[k0 - nk - j:N - nk - j])
    Phi = np.column_stack(cols)
    return Phi, y[k0:], k0


def mq_lote(Phi, Y):
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return theta


def nrmse(y_real, y_est):
    """Ajuste em % (100 = perfeito; 0 = igual a predizer a media)."""
    return 100.0 * (1 - np.linalg.norm(y_real - y_est) /
                    np.linalg.norm(y_real - np.mean(y_real)))


def simulacao_livre(theta, na, nb, nk, y, u, k0):
    """Simula o modelo em malha aberta (so usa u e condicoes iniciais)."""
    ys = np.zeros(len(y))
    ys[:k0] = y[:k0]
    for k in range(k0, len(y)):
        v = 0.0
        for i in range(1, na + 1):
            v += theta[i - 1] * ys[k - i]
        for j in range(nb):
            v += theta[na + j] * u[k - nk - j]
        ys[k] = v
    return ys


def rls(y, u, na, nb, nk, lam, theta0=None, p0=1.5, traco_max=3.0):
    N = len(y)
    p = na + nb
    k0 = max(na, nb + nk - 1)
    theta = np.zeros(p) if theta0 is None else theta0.copy()
    P = p0 * np.eye(p)
    hist_theta = np.full((N, p), np.nan)
    y_pred = np.full(N, np.nan)
    for k in range(k0, N):
        phi = np.array([y[k - i] for i in range(1, na + 1)] +
                       [u[k - nk - j] for j in range(nb)])
        y_pred[k] = phi @ theta
        r = y[k] - y_pred[k]
        Pphi = P @ phi
        K = Pphi / (lam + phi @ Pphi)
        theta = theta + K * r
        P = (P - np.outer(K, Pphi)) / lam
        P = 0.5 * (P + P.T)              # mantem P simetrica (estabilidade numerica)
        tr = np.trace(P)                 # salvaguarda numerica: limita o traco de P
        if tr > traco_max:               # (evita 'estouro' com excitacao fraca)
            P *= traco_max / tr
        hist_theta[k] = theta
    return hist_theta, y_pred


def autocorr(x, max_lag):
    x = x - x.mean()
    c = np.correlate(x, x, mode='full')
    c = c[len(x) - 1:] / c[len(x) - 1]
    return c[:max_lag + 1]


def corr_cruzada(e, u, max_lag):
    e = e - e.mean()
    u = u - u.mean()
    n = len(e)
    den = np.sqrt(np.sum(e**2) * np.sum(u**2))
    lags = np.arange(-max_lag, max_lag + 1)
    r = []
    for L in lags:
        if L >= 0:
            r.append(np.sum(e[L:] * u[:n - L]) / den)
        else:
            r.append(np.sum(e[:n + L] * u[-L:]) / den)
    return lags, np.array(r)

# =============================================================================
# A. DADOS E PRE-PROCESSAMENTO
# =============================================================================
df = pd.read_csv('dados_simulacao.csv')
t = df['tempo_s'].values
u_raw = df['trafego_u'].values
y_raw = df['atraso_y'].values
TS = t[1] - t[0]
N = len(t)

i_est = t <= T_EST
i_val = (t > T_EST) & (t <= T_VAL)
n_est, n_val = int(i_est.sum()), int(i_val.sum())

u_med, y_med = u_raw[i_est].mean(), y_raw[i_est].mean()
u = u_raw - u_med
y = y_raw - y_med
print(f"Dados: {N} amostras | Ts = {TS*1000:.0f} ms | estimacao = {n_est} | "
      f"validacao = {n_val}")
print(f"Medias removidas (janela de estimacao): u = {u_med:.3f} Gbps | "
      f"y = {y_med:.4f} ms")

# =============================================================================
# B. ARX EM LOTE: COMPARACAO DE ORDENS
# =============================================================================
ye, ue = y[i_est], u[i_est]
yv_full, uv_full = y[t <= T_VAL], u[t <= T_VAL]    # contexto p/ validacao

candidatos = []
ordens = ([(na, nb, nk) for na in range(0, ORDEM_MAX + 1)
           for nb in range(1, ORDEM_MAX + 1) for nk in NK_LISTA]
          if SELECIONAR_ORDEM else [ORDEM_FIXA])

for (na, nb, nk) in ordens:
    Phi, Y, k0 = regressores(ye, ue, na, nb, nk)
    th = mq_lote(Phi, Y)
    res = Y - Phi @ th
    Ne, p = len(Y), na + nb
    s2 = np.mean(res**2)
    aic = Ne * np.log(s2) + 2 * p
    fpe = s2 * (1 + p / Ne) / (1 - p / Ne)
    # validacao: predicao 1 passo e simulacao livre
    Phi_v, Y_v, k0v = regressores(yv_full, uv_full, na, nb, nk)
    sel = (t[k0v:len(yv_full)] > T_EST)
    fit_1p = nrmse(Y_v[sel], (Phi_v @ th)[sel])
    ys = simulacao_livre(th, na, nb, nk, yv_full, uv_full, k0v)
    iv = t[:len(yv_full)] > T_EST
    fit_sim = nrmse(yv_full[iv], ys[iv])
    candidatos.append(dict(na=na, nb=nb, nk=nk, p=p, aic=aic, fpe=fpe,
                           fit_1p=fit_1p, fit_sim=fit_sim, theta=th, s2=s2))

cand = pd.DataFrame([{k: v for k, v in c.items() if k != 'theta'}
                     for c in candidatos])
# Criterio: modelo MAIS SIMPLES (menor p) dentro de DELTA_AIC do minimo.
# Diferencas de AIC < ~2 nao sao significativas; evita sobreajuste.
DELTA_AIC = 2.0
aic_min = cand['aic'].min()
elegiveis = cand[cand['aic'] <= aic_min + DELTA_AIC]
melhor_idx = int(elegiveis.sort_values(['p', 'aic']).index[0])
best = candidatos[melhor_idx]
na, nb, nk = best['na'], best['nb'], best['nk']
theta_lote = best['theta']

if SELECIONAR_ORDEM:
    print("\nTop 6 por AIC (ordens testadas: na<=%d, nb<=%d, nk em %s):"
          % (ORDEM_MAX, ORDEM_MAX, NK_LISTA))
    print(cand.sort_values('aic').head(6).to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))
print(f"\nModelo escolhido: ARX(na={na}, nb={nb}, nk={nk})  "
      f"| ajuste 1-passo (validacao) = {best['fit_1p']:.1f}% "
      f"| simulacao livre = {best['fit_sim']:.1f}%")
nomes = [f"a{i}" for i in range(1, na + 1)] + [f"b{j+1}" for j in range(nb)]
for n_, v_ in zip(nomes, theta_lote):
    print(f"   {n_} = {v_:.5f}")

# residuo do modelo escolhido na validacao (modelo congelado)
Phi_all, Y_all, k0 = regressores(y, u, na, nb, nk)
res_all = np.full(N, np.nan)
res_all[k0:] = Y_all - Phi_all @ theta_lote
sigma2_val = np.nanvar(res_all[i_val])
sigma2_est = np.nanvar(res_all[i_est])
print(f"Variancia do residuo: estimacao = {sigma2_est:.3e} | "
      f"validacao = {sigma2_val:.3e} ms^2")

# Baseline ingenua: y_hat[k] = y[k-1]   (para nao se enganar com a escala)
base = np.full(N, np.nan)
base[1:] = y[:-1]
fit_base = nrmse(y[i_val], base[i_val])
fit_mod = nrmse(y[i_val], (y - res_all)[i_val])
print(f"Ajuste 1-passo na validacao: modelo = {fit_mod:.1f}% | "
      f"baseline y[k-1] = {fit_base:.1f}%")

# =============================================================================
# C. VALIDACAO DO RESIDUO
# =============================================================================
if VALIDAR_RESIDUO:
    rv = res_all[i_val]
    uv = u[i_val]
    ML = 30
    ac = autocorr(rv, ML)
    lags_cc, cc = corr_cruzada(rv, uv, ML)
    lim = 1.96 / np.sqrt(len(rv))
    fora_ac = int(np.sum(np.abs(ac[1:]) > lim))
    fora_cc = int(np.sum(np.abs(cc) > lim))
    print(f"\nBrancura: {fora_ac}/{ML} lags fora de +/-{lim:.3f} "
          f"(esperado ~{0.05*ML:.1f} por acaso)")
    print(f"Correlacao cruzada residuo x u: {fora_cc}/{2*ML+1} lags fora "
          f"(esperado ~{0.05*(2*ML+1):.1f}); lags: "
          f"{[int(l) for l in lags_cc[np.abs(cc) > lim]]}")
    print("   (lag > 0: residuo correlaciona com entrada PASSADA -> dinamica nao modelada;"
          " lag < 0: entrada futura, esperado se u e autocorrelacionada)")

# =============================================================================
# D. RLS COM FATOR DE ESQUECIMENTO
# =============================================================================
resultados_rls = {}
for lam in LAMBDAS:
    th_h, yp = rls(y, u, na, nb, nk, lam)
    resultados_rls[lam] = (th_h, yp)

print("\nRLS - sensibilidade a lambda (janela de validacao, saudavel):")
print("  lambda | desvio-padrao de theta | ajuste 1-passo | "
      "|theta_RLS - theta_lote| medio")
for lam in LAMBDAS:
    th_h, yp = resultados_rls[lam]
    dp = np.nanstd(th_h[i_val], axis=0)
    dif = np.nanmean(np.abs(th_h[i_val] - theta_lote), axis=0)
    fit = nrmse(y[i_val], yp[i_val])
    print(f"  {lam:5.3f}  | {np.array2string(dp, precision=4)} | "
          f"{fit:6.1f}% | {np.array2string(dif, precision=4)}")

th_ref, yp_ref = resultados_rls[LAMBDA_REF]
pos = t > T_VAL
print(f"\nRLS (lambda={LAMBDA_REF}) - parametros medios: "
      f"saudavel(val) = {np.array2string(np.nanmean(th_ref[i_val], axis=0), precision=4)}"
      f" | pos-falha = {np.array2string(np.nanmean(th_ref[pos], axis=0), precision=4)}")

# =============================================================================
# E. SALVAR MODELO E RESULTADOS
# =============================================================================
modelo = dict(na=na, nb=nb, nk=nk, theta=[float(x) for x in theta_lote],
              u_media=float(u_med), y_media=float(y_med),
              sigma2_residuo=float(sigma2_val), sigma2_estimacao=float(sigma2_est),
              T_EST=T_EST, T_VAL=T_VAL, LAMBDA_REF=LAMBDA_REF, TS=float(TS))
with open('modelo_arx.json', 'w') as f:
    json.dump(modelo, f, indent=2)

out = df[['k', 'tempo_s', 'trafego_u', 'atraso_y']].copy()
for i, n_ in enumerate(nomes):
    out[f'{n_}_rls'] = th_ref[:, i]
out['y_predito_rls'] = yp_ref + y_med
out['residuo_modelo_fixo'] = res_all
out.to_csv('dados_rls.csv', index=False)
print("[OK] 'modelo_arx.json' e 'dados_rls.csv' salvos.")

# =============================================================================
# GRAFICOS
# =============================================================================
fig, ax = plt.subplots(4, 1, figsize=(13, 14))
fig.suptitle(f'Script 2: Identificacao ARX({na},{nb},{nk}) e RLS - Rede 5G/OTN',
             fontsize=13, fontweight='bold')

# 1) predicao 1-passo vs real (zoom na validacao + inicio da falha)
z = (t > T_VAL - 30) & (t <= T_VAL + 30)
ax[0].plot(t[z], y_raw[z], color='steelblue', lw=0.7, label='y medido')
ax[0].plot(t[z], (y - res_all)[z] + y_med, color='darkorange', lw=0.9,
           label='Predicao 1-passo (modelo congelado)')
ax[0].axvline(T_FALHA, color='red', ls=':', lw=1.5, label='Falha')
ax[0].axhline(1.0, color='red', ls='--', lw=1, label='SLA 1 ms')
ax[0].set_title('Predicao 1-passo com modelo congelado (ajustado antes da falha)')
ax[0].set_ylabel('Atraso [ms]'); ax[0].set_xlabel('Tempo [s]')
ax[0].legend(fontsize=8, ncol=2); ax[0].grid(True, alpha=0.4)

# 2) parametros RLS
cmap = ['purple', 'teal', 'darkorange', 'green', 'brown', 'blue']
for i, n_ in enumerate(nomes):
    ax[1].plot(t, th_ref[:, i], color=cmap[i % 6], lw=0.9,
               label=f'{n_} (RLS, lambda={LAMBDA_REF})')
    ax[1].axhline(theta_lote[i], color=cmap[i % 6], ls=':', lw=0.8)
ax[1].axvline(T_FALHA, color='red', ls=':', lw=1.5)
ax[1].axvspan(0, T_EST, alpha=0.05, color='green')
ax[1].set_title('Parametros estimados pelo RLS (pontilhado = MQ em lote). '
                'Verde = janela de estimacao')
ax[1].set_xlabel('Tempo [s]'); ax[1].legend(fontsize=8, ncol=3)
ax[1].grid(True, alpha=0.4)

# 3) sensibilidade a lambda para o 1o parametro
for lam, c in zip(LAMBDAS, ['tab:blue', 'tab:orange', 'tab:green']):
    ax[2].plot(t, resultados_rls[lam][0][:, 0], color=c, lw=0.9,
               label=f'{nomes[0]}, lambda = {lam}')
ax[2].axvline(T_FALHA, color='red', ls=':', lw=1.5)
ax[2].set_title(f'Efeito do fator de esquecimento em {nomes[0]} '
                '(rastreio rapido x ruido)')
ax[2].set_xlabel('Tempo [s]'); ax[2].legend(fontsize=8); ax[2].grid(True, alpha=0.4)

# 4) brancura e correlacao cruzada
if VALIDAR_RESIDUO:
    ax[3].stem(np.arange(ML + 1), ac, linefmt='gray', markerfmt='o',
               basefmt='k-', label='Autocorrelacao do residuo')
    ax[3].plot(lags_cc, cc, 's', color='tab:red', ms=4,
               label='Correlacao cruzada residuo x u (lag<0 a esq.)')
    ax[3].axhline(lim, color='red', ls='--'); ax[3].axhline(-lim, color='red', ls='--')
    ax[3].set_title('Validacao (janela saudavel de validacao): '
                    f'limites 95% = +/-{lim:.3f}')
    ax[3].set_xlabel('Defasagem (lags)'); ax[3].set_xlim(-ML, ML)
    ax[3].legend(fontsize=8); ax[3].grid(True, alpha=0.4)
else:
    ax[3].axis('off')
plt.tight_layout()
plt.savefig('grafico_rls.png', dpi=150, bbox_inches='tight')
print("[OK] Grafico salvo em 'grafico_rls.png'")
