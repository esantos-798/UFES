"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 7: Planta em nivel de pacote com parametros de Rocha et al. (2023)
          e comparacao com o limite de pior caso do calculo de rede
==============================================================================

OBJETIVO
    Ancorar a planta do projeto no artigo de referencia [1]:
      (1) usar os parametros dele (pacotes de 128 B a cada 1 ms por UE, eMBB de
          1500 B, no de 1,2 Gbps, fator de overhead do split O6, SLA de 1 ms);
      (2) comparar o atraso de fila simulado com o limite de pior caso
          d_max = T + sigma/R (Eq. 9 do artigo, com o empacotador da Eq. 14).

CENARIO (no v1 do artigo, vDU 1, split O6, Tabela X)
    - Capacidade do no: C = 1,2 Gbps.
    - URLLC: F UEs, cada um com 1.000 pacotes/s de 128 B x 1,0704 (overhead do O6)
      = 137,0 B (Tabelas V e VIII). F ate 80 (F_urllc do vDU 1 na Tabela X).
    - eMBB: pacotes de 1500 B x 1,0060 = 1509 B, Poisson, 29,201 Mbps (20% de demanda,
      Tabela VI), como fluxo concorrente.
    - Servidor sem preempcao com prioridade estatica para o URLLC (hipotese do
      proprio artigo na analise do empacotador, Eq. 14). O eMBB bloqueia o URLLC
      no maximo por um pacote (1509 B / C = 10,1 us).

MODELOS DE CHEGADA DO URLLC
    - periodico: cada UE envia 1 pacote por ms com fase aleatoria (conforma a
      curva de chegada do artigo: sigma = 1 pacote por UE, rho = 1,024 Mbps);
    - Poisson: modelo usado nas simulacoes OMNeT++ do artigo (sec. IV-A).

LIMITES DE PIOR CASO (rate-latency, empacotador subtrai l_max)
    prioridade (R = C):                d_max = (l_max + F L_u) / C
    fatia WRR do artigo (R = 0,7 C):   d_max = (l_max + F L_u) / (0,7 C)
    com F L_u = sigma = rajada agregada em bits e l_max = pacote eMBB em bits.

LIMITACOES
    No unico (sem os varios saltos e a rota do vDU 2 da Fig. 10 do artigo),
    sem escalonador WRR exato e sem atraso de propagacao/processamento.
==============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = 1.2e9                               # capacidade do no [bps]
L_U = 128 * 1.0704 * 8                  # pacote URLLC com overhead O6 [bits]
L_E = 1500 * 1.0060 * 8                 # pacote eMBB com overhead [bits]
LAMBDA_UE = 1000.0                      # pacotes/s por UE URLLC (1,024 Mbps / 1024 bits)
RATE_EMBB = 29.201e6                    # demanda eMBB [bps]
LAMBDA_E = RATE_EMBB / L_E              # pacotes/s eMBB
SHARE_U = 0.7                           # fatia URLLC no no v1 (Tabela X)
SLA = 1e-3
S_U, S_E = L_U / C, L_E / C
T_SIM = 40.0                            # duracao de cada rodada [s]
F_LISTA = [10, 20, 40, 60, 80]
rng = np.random.default_rng(7)


def chegadas_urllc(F, modelo, T):
    if modelo == 'periodico':
        fases = rng.uniform(0, 1 / LAMBDA_UE, F)
        n = int(T * LAMBDA_UE)
        t = (fases[:, None] + np.arange(n)[None, :] / LAMBDA_UE).ravel()
        return np.sort(t)
    taxa = F * LAMBDA_UE                  # superposicao de F processos de Poisson
    gaps = rng.exponential(1 / taxa, int(T * taxa * 1.05) + 10)
    t = np.cumsum(gaps)
    return t[t < T]


def chegadas_embb(T):
    gaps = rng.exponential(1 / LAMBDA_E, int(T * LAMBDA_E * 1.05) + 10)
    t = np.cumsum(gaps)
    return t[t < T]


def simular_no(a_u, a_e):
    """Servidor sem preempcao, prioridade estatica para o URLLC."""
    au, ae = a_u.tolist(), a_e.tolist()
    nu, ne = len(au), len(ae)
    atraso = [0.0] * nu
    iu = ie = 0
    t = 0.0
    INF = float('inf')
    while iu < nu:
        a = au[iu]
        e = ae[ie] if ie < ne else INF
        if a <= t:                         # URLLC esperando
            t += S_U
            atraso[iu] = t - a
            iu += 1
        elif e <= t:                       # so eMBB esperando (servico nao preemptivo)
            t += S_E
            ie += 1
        elif a <= e:                       # ocioso: comeca o URLLC
            t = a + S_U
            atraso[iu] = S_U
            iu += 1
        else:                              # ocioso: comeca o eMBB
            t = e + S_E
            ie += 1
    return np.array(atraso)


def limites(F):
    sigma = F * L_U
    return (L_E + sigma) / C, (L_E + sigma) / (SHARE_U * C)


print("Planta de pacotes com parametros de Rocha et al. (2023): no v1, C = 1,2 Gbps, "
      f"pacote URLLC = {L_U/8:.1f} B, eMBB = {L_E/8:.0f} B a {RATE_EMBB/1e6:.1f} Mbps")
print(f"Servico: URLLC {S_U*1e6:.2f} us; eMBB {S_E*1e6:.2f} us; simulacao de {T_SIM:.0f} s por ponto\n")
print(" F  | modelo     | util. | media[us] | p99[us] | p99,9[us] | max[us] | "
      "d_max prio[us] | d_max WRR 0,7[us] | pacotes > prio")
res = {}
for modelo in ['periodico', 'poisson']:
    for F in F_LISTA:
        a_u = chegadas_urllc(F, modelo, T_SIM)
        a_e = chegadas_embb(T_SIM)
        d = simular_no(a_u, a_e)
        b_prio, b_wrr = limites(F)
        util = F * LAMBDA_UE * L_U / C + RATE_EMBB / C
        res[(modelo, F)] = d
        print(f" {F:2d} | {modelo:<10} | {util:5.3f} | {d.mean()*1e6:9.2f} | "
              f"{np.percentile(d, 99)*1e6:7.2f} | {np.percentile(d, 99.9)*1e6:9.2f} | "
              f"{d.max()*1e6:7.2f} | {b_prio*1e6:14.2f} | {b_wrr*1e6:17.2f} | "
              f"{100*np.mean(d > b_prio):.4f}%")

# ---------------------------------------------------------------------------
# Memoria da fila vista por um polling com periodo Ts (F = 80, Poisson)
# ---------------------------------------------------------------------------
F = 80
a_u = chegadas_urllc(F, 'poisson', T_SIM)
d = res[('poisson', F)] if len(res[('poisson', F)]) == len(a_u) else simular_no(a_u, chegadas_embb(T_SIM))
print(f"\nMemoria da fila na escala de polling (F = {F}, Poisson): autocorrelacao no lag 1 "
      "do atraso medio por intervalo Ts")
ts_lista = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
acf = []
for ts in ts_lista:
    idx = (a_u // ts).astype(int)
    n = idx.max() + 1
    soma = np.bincount(idx, weights=d, minlength=n)
    cont = np.bincount(idx, minlength=n)
    ok = cont > 0
    y = np.where(ok, soma / np.maximum(cont, 1), np.nan)
    y1, y2 = y[:-1], y[1:]
    m = ~np.isnan(y1) & ~np.isnan(y2)
    r = np.corrcoef(y1[m], y2[m])[0, 1]
    acf.append(r)
    print(f"   Ts = {ts*1e3:7.2f} ms | intervalos com pacote = {100*ok.mean():5.1f}% | "
          f"autocorrelacao lag 1 = {r:+.3f}")

# ---------------------------------------------------------------------------
# Grafico
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for modelo, cor in [('periodico', 'tab:green'), ('poisson', 'tab:blue')]:
    mx = [res[(modelo, F)].max() * 1e6 for F in F_LISTA]
    p999 = [np.percentile(res[(modelo, F)], 99.9) * 1e6 for F in F_LISTA]
    ax[0].plot(F_LISTA, mx, 'o-', color=cor, label=f'maximo simulado ({modelo})')
    ax[0].plot(F_LISTA, p999, 's--', color=cor, alpha=0.6, label=f'p99,9 ({modelo})')
ax[0].plot(F_LISTA, [limites(F)[0] * 1e6 for F in F_LISTA], 'k-', lw=2, label='limite d_max (prioridade, R = C)')
ax[0].plot(F_LISTA, [limites(F)[1] * 1e6 for F in F_LISTA], 'r--', lw=2, label='limite d_max (fatia WRR 0,7)')
ax[0].axhline(SLA * 1e6, color='gray', ls=':', label='SLA = 1 ms')
ax[0].set_yscale('log'); ax[0].set_xlabel('Numero de UEs URLLC (F)'); ax[0].set_ylabel('Atraso de fila [us]')
ax[0].set_title('Atraso simulado x limite de calculo de rede'); ax[0].legend(fontsize=7); ax[0].grid(True, alpha=0.4, which='both')
ax[1].semilogx(np.array(ts_lista) * 1e3, acf, 'o-', color='tab:purple')
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set_xlabel('Ts [ms]'); ax[1].set_ylabel('autocorrelacao lag 1 do atraso medio')
ax[1].set_title('Memoria vista pelo polling (F = 80, Poisson)'); ax[1].grid(True, alpha=0.4, which='both')
plt.tight_layout()
plt.savefig('grafico_planta_pacotes.png', dpi=130, bbox_inches='tight')
print("\n[OK] 'grafico_planta_pacotes.png' salvo.")
