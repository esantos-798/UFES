"""
==============================================================================
PROJETO - Identificacao de Sistemas | UFES 2026
SCRIPT 8: Analise do periodo de amostragem (Ts) com planta de PACOTES em regime
          congestionado (rede Menor do artigo FGKCJ-2023: 8 filas, WRR por pacote)
==============================================================================

DOIS MODOS
    python script8_Ts_planta_pacotes.py replica
        Usa uma replica em Python da rede Menor (numba): 4 filas URLLC (pacote de
        1,1 kbit, chegadas Poisson) e 4 filas eMBB (pacote de 79,5 kbit, chegadas
        periodicas com fase aleatoria), servidor SR4 com WRR por PACOTE (mesma
        logica do WrrScheduler do INET: buckets decrementam por pacote e so
        reabastecem quando nenhuma fila ativa tem bucket; varredura dos gates na
        ordem Q6 Q7 Q2 Q3 Q8 Q4 Q1 Q5).
    python script8_Ts_planta_pacotes.py dataset <pasta_dataset> [sr_gbps] [peso] [prefixo_config]
        Usa o dataset REAL gerado no OMNeT++ (runs.csv e queue.csv do
        export_dataset.py). Seleciona as replicas Menor_rep* com interval = 1,
        taxa do SR4 e peso URLLC indicados (padrao: 1.1 e 1; o prefixo da config e
        'Menor_rep' por padrao, e 'DelaySweep' para as replicas do vary_delay.py;
        se a duracao mediana das replicas for >= 5 s, usa Ts de 1 a 200 ms) e usa
        arrival = time_s - queueing_time_s como instante de chegada na fila.

SINAIS (visao de caixa-preta de um polling de periodo Ts)
    u[k] = carga ofertada total no intervalo [Gbps]  (contadores de interface)
    y[k] = tempo de fila medio dos pacotes URLLC que chegaram no intervalo [us]

ANALISE (mesma do Script 5, convencao das aulas y(k) = -a1 y(k-1) + b1 u(k) + e(k))
    a1 por MQ, ordem por AIC (modelo mais simples dentro de 2 unidades do menor),
    fracao de replicas com modelo dinamico e constante de tempo equivalente.

LIMITACOES
    - O modo 'replica' NAO esta calibrado contra o dataset do OMNeT++; serve para
      comparar a ordem de grandeza e o comportamento em funcao de Ts. Os numeros
      definitivos devem vir do modo 'dataset'.
    - No modo 'dataset', o numero de bits por pacote e suposto (URLLC 1096 b, eMBB 39200 b,
      estimado de runs.csv) porque o queue.csv nao traz os bits; isso so muda a ESCALA de u.
==============================================================================
"""

import sys
import numpy as np
import numba as nb
import pandas as pd

BITS_U, BITS_E = 1096.0, 79500.0
BITS_E_DATASET = 39200.0     # eMBB no dataset: 954 Mbps / (243.374 pacotes em 10 s) ~ 39,2 kbit/pacote (confira com o seu modelo)
GATE_CLS = np.array([1, 0, 1, 0, 1, 1, 0, 0])      # 1 = eMBB, 0 = URLLC; gates: Q6 Q7 Q2 Q3 Q8 Q4 Q1 Q5
LOAD_U, LOAD_E = 102e6, 954e6                      # carga ofertada medida no relatorio [bps]
TS_LISTA = [0.001, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.500]
TS_DATASET = [0.0002, 0.0005, 0.0007, 0.001, 0.0013, 0.002, 0.0029, 0.005, 0.010, 0.020]   # replicas do OMNeT++ sao curtas (~0,5 s)
TS_LONGO = [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200]    # usado se a duracao mediana >= 5 s
WARMUP_FRAC = 0.10                                                  # descarta o transitorio inicial (fila partindo vazia)
N_MIN = 100                                                         # minimo de amostras para identificar
T_SIM, T_EST = 60.0, 40.0
ORDEM_MAX, NK_LISTA, DELTA_AIC = 3, [0, 1], 2.0


@nb.njit(cache=True)
def wrr(arr, start, end, bits, rate, weights):
    n = arr.shape[0]
    head = start.copy()
    bucket = weights.copy()
    wait = np.zeros(n)
    t = 0.0
    done = 0
    while done < n:
        pick = -1
        for i in range(8):
            if head[i] < end[i] and arr[head[i]] <= t and bucket[i] > 0:
                pick = i
                break
        if pick < 0:
            anyw = False
            for i in range(8):
                if head[i] < end[i] and arr[head[i]] <= t:
                    anyw = True
                    break
            if anyw:
                for i in range(8):
                    bucket[i] = weights[i]
                for i in range(8):
                    if head[i] < end[i] and arr[head[i]] <= t and bucket[i] > 0:
                        pick = i
                        break
            else:
                tn = 1e30
                for i in range(8):
                    if head[i] < end[i] and arr[head[i]] < tn:
                        tn = arr[head[i]]
                t = tn
                continue
        wait[head[pick]] = t - arr[head[pick]]
        t += bits[pick] / rate
        bucket[pick] -= 1
        head[pick] += 1
        done += 1
    return wait


def replica(T, sr_bps, w, seed, carga=1.0):
    rng = np.random.default_rng(seed)
    arrs = []
    for g in range(8):
        if GATE_CLS[g] == 0:
            lam = carga * LOAD_U / 4 / BITS_U
            n = int(lam * T * 1.05) + 100
            t = np.cumsum(rng.exponential(1 / lam, n))
        else:
            lam = carga * LOAD_E / 4 / BITS_E
            per = 1 / lam
            t = rng.uniform(0, per) + np.arange(int(T / per) + 1) * per
        arrs.append(t[t < T])
    arr = np.concatenate(arrs)
    lens = np.array([len(a) for a in arrs])
    end = np.cumsum(lens).astype(np.int64)
    start = end - lens
    bits = np.where(GATE_CLS == 0, BITS_U, BITS_E).astype(float)
    weights = np.array([1, w, 1, w, 1, 1, w, w], dtype=np.int64)
    wait = wrr(arr, start, end, bits, sr_bps, weights)
    a_u = np.concatenate([arrs[g] for g in range(8) if GATE_CLS[g] == 0])
    w_u = np.concatenate([wait[start[g]:end[g]] for g in range(8) if GATE_CLS[g] == 0])
    a_e = np.concatenate([arrs[g] for g in range(8) if GATE_CLS[g] == 1])
    return a_u, w_u, a_e


def series(a_u, w_u, a_e, T, Ts, bits_e=None):
    bits_e = BITS_E if bits_e is None else bits_e
    n = int(T / Ts)
    iu = np.minimum((a_u / Ts).astype(int), n - 1)
    ie = np.minimum((a_e / Ts).astype(int), n - 1)
    cu = np.bincount(iu, minlength=n)
    ce = np.bincount(ie, minlength=n)
    soma = np.bincount(iu, weights=w_u, minlength=n)
    y = np.where(cu > 0, soma / np.maximum(cu, 1), np.nan) * 1e6          # us
    u = (cu * BITS_U + ce * bits_e) / Ts / 1e9                            # Gbps
    ok = ~np.isnan(y)
    # preenche intervalos sem pacote URLLC pelo vizinho anterior (so ocorre em Ts muito pequeno)
    if not ok.all():
        idx = np.where(ok, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        y = y[idx]
    return u, y


def regs(y, u, na, nb, nk):
    k0 = max(na, nb + nk - 1)
    N = len(y)
    cols = [-y[k0 - i:N - i] for i in range(1, na + 1)] + \
           [u[k0 - nk - j:N - nk - j] for j in range(nb)]
    return np.column_stack(cols), y[k0:]


def identificar(u, y):
    u = u - u.mean()
    y = y - y.mean()
    cand = []
    for na in range(0, ORDEM_MAX + 1):
        for nb in range(1, ORDEM_MAX + 1):
            for nk in NK_LISTA:
                P, Y = regs(y, u, na, nb, nk)
                th = np.linalg.lstsq(P, Y, rcond=None)[0]
                s2 = np.mean((Y - P @ th) ** 2)
                cand.append((len(Y) * np.log(s2) + 2 * (na + nb), na + nb, (na, nb, nk)))
    amin = min(c[0] for c in cand)
    el = sorted([c for c in cand if c[0] <= amin + DELTA_AIC], key=lambda c: (c[1], c[0]))
    ordem = el[0][2]
    P, Y = regs(y, u, 1, 1, 0)
    a1, b1 = np.linalg.lstsq(P, Y, rcond=None)[0]
    ac1 = np.corrcoef(y[:-1], y[1:])[0, 1]
    return ordem, a1, b1, ac1


def resumo(linhas, titulo, ts_lista=None):
    print(f"\n{titulo}")
    print(" Ts [ms] | a1 mediana [IQR]          | autocorr. lag1 de y | modelo dinamico | tau equivalente [ms] | N amostras (estimacao)")
    for ts in (ts_lista or TS_LISTA):
        d = [l for l in linhas if abs(l['Ts'] - ts) < 1e-9]
        if not d:
            continue
        a1 = np.array([l['a1'] for l in d])
        ac = np.array([l['ac1'] for l in d])
        din = sum(1 for l in d if l['ordem'] != (0, 1, 0))
        polo = -np.median(a1)
        tau = -ts / np.log(polo) * 1e3 if 0 < polo < 1 else float('nan')
        print(f" {ts*1e3:7.1f} | {np.median(a1):+.3f} [{np.quantile(a1,.25):+.3f}, {np.quantile(a1,.75):+.3f}] "
              f"| {np.median(ac):+.3f}              | {din:4d}/{len(d)}        | {tau:8.1f}             | {int(np.median([l.get('N', 0) for l in d]))}")


def espectro_medio(lista_y, ts, nseg=2048):
    """Periodograma de Welch (Hann, 50% de sobreposicao) medio sobre as replicas; devolve f, P."""
    ps = []
    w = np.hanning(nseg)
    for y in lista_y:
        y = y - y.mean()
        acc, cnt = 0.0, 0
        for i in range(0, len(y) - nseg + 1, nseg // 2):
            seg = (y[i:i + nseg] - y[i:i + nseg].mean()) * w
            acc = acc + np.abs(np.fft.rfft(seg)) ** 2
            cnt += 1
        if cnt:
            ps.append(acc / cnt / (w ** 2).sum())
    f = np.fft.rfftfreq(nseg, ts)
    return f, np.mean(ps, axis=0)


def imprimir_picos(lista_y, ts):
    f, P = espectro_medio(lista_y, ts)
    P, f = P[1:], f[1:]                       # sem a componente DC
    med = np.median(P)
    idx = [i for i in range(1, len(P) - 1) if P[i] > P[i - 1] and P[i] > P[i + 1]]
    idx = sorted(idx, key=lambda i: -P[i])[:5]
    print(f"\nEspectro do atraso medio de fila (Ts = {ts*1e3:.0f} ms; media das replicas): picos")
    print(" frequencia [Hz] | periodo [ms] | pico / mediana do espectro")
    for i in idx:
        print(f" {f[i]:15.2f} | {1e3 / f[i]:12.1f} | {P[i] / med:10.1f}")


def modo_replica():
    regimes = [(1.1e9, 1, 'rho = 0,96 (SR4 = 1,1 Gbps), w = 1'),
               (1.2e9, 1, 'rho = 0,88 (SR4 = 1,2 Gbps), w = 1')]
    n_seeds = 10
    for sr, w, nome in regimes:
        linhas = []
        for s in range(n_seeds):
            a_u, w_u, a_e = replica(T_SIM, sr, w, 100 + s)
            for ts in TS_LISTA:
                u, y = series(a_u, w_u, a_e, T_SIM, ts)
                ne = int(T_EST / ts)
                ordem, a1, b1, ac1 = identificar(u[:ne], y[:ne])
                linhas.append(dict(Ts=ts, ordem=ordem, a1=a1, b1=b1, ac1=ac1, N=ne))
        resumo(linhas, f"REPLICA - {nome} ({n_seeds} sementes de {T_SIM:.0f} s; estimacao em {T_EST:.0f} s)")


def modo_dataset(pasta, sr_gbps=1.1, peso=1, prefixo='Menor_rep'):
    runs = pd.read_csv(f"{pasta}/runs.csv")
    runs = runs[runs['config'].str.startswith(prefixo) & (runs['interval'].astype(str) == '1')]
    runs = runs.assign(sr=runs['sr_bps'].astype(str).str.replace('bps', '').astype(float) / 1e9,
                       w=runs['weights'].astype(str).str.split().str[1])
    runs = runs[(abs(runs['sr'] - sr_gbps) < 1e-6) & (runs['w'] == str(peso))]
    chaves = set(zip(runs['config'], runs['run'].astype(str)))
    if not chaves:
        sys.exit("Nenhuma replica encontrada com esse SR4 e peso.")
    blocos = []
    cfgs = {c for c, _ in chaves}
    for bloco in pd.read_csv(f"{pasta}/queue.csv", usecols=['config', 'run', 'cls', 'time_s', 'queueing_time_s'],
                             chunksize=1_000_000):
        bloco = bloco[bloco['config'].isin(cfgs)]
        if len(bloco):
            blocos.append(bloco[[k in chaves for k in zip(bloco['config'], bloco['run'].astype(str))]])
    q = pd.concat(blocos) if blocos else pd.DataFrame(columns=['config', 'run', 'cls', 'time_s', 'queueing_time_s'])
    linhas, duracoes, ys1ms = [], [], []
    for (cfg, run), g in q.groupby(['config', 'run']):
        arr_all = (g['time_s'] - g['queueing_time_s']).values
        t0 = arr_all.min()
        arr = arr_all - t0
        T = arr.max()
        duracoes.append(T)
        mu = g['cls'].values == 'URLLC'
        a_u, w_u = arr[mu], g['queueing_time_s'].values[mu]
        a_e = arr[~mu]
        tw = WARMUP_FRAC * T                                   # descarta o transitorio inicial
        mu2, me2 = a_u >= tw, a_e >= tw
        a_u2, w_u2, a_e2 = a_u[mu2] - tw, w_u[mu2], a_e[me2] - tw
        T2 = T - tw
        lista_ts = TS_LONGO if T >= 5.0 else TS_DATASET
        for ts in lista_ts:
            n_tot = int(T2 / ts)
            if n_tot < N_MIN:
                continue
            u, y = series(a_u2, w_u2, a_e2, T2, ts, BITS_E_DATASET)
            if abs(ts - 0.001) < 1e-9:
                ys1ms.append(y)
            ne = int(0.67 * len(y))
            ordem, a1, b1, ac1 = identificar(u[:ne], y[:ne])
            linhas.append(dict(Ts=ts, ordem=ordem, a1=a1, b1=b1, ac1=ac1, N=ne))
    d = np.array(duracoes)
    print(f"{len(chaves)} replicas; duracao de cada replica: min = {d.min():.3f} s, mediana = {np.median(d):.3f} s, "
          f"max = {d.max():.3f} s; descartados os primeiros {100*WARMUP_FRAC:.0f}% de cada uma (transitorio)")
    if not linhas:
        print("Replicas curtas demais para os Ts testados (minimo de %d amostras)." % N_MIN)
        return
    lista_ts = TS_LONGO if np.median(d) >= 5.0 else TS_DATASET
    resumo(linhas, f"DATASET OMNeT++ - SR4 = {sr_gbps} Gbps, peso URLLC = {peso}", lista_ts)
    if ys1ms and len(ys1ms[0]) >= 4096:
        imprimir_picos(ys1ms, 0.001)


if __name__ == '__main__':
    modo = sys.argv[1] if len(sys.argv) > 1 else 'replica'
    if modo == 'replica':
        modo_replica()
    elif modo == 'dataset':
        modo_dataset(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.1,
                     int(sys.argv[4]) if len(sys.argv) > 4 else 1,
                     sys.argv[5] if len(sys.argv) > 5 else 'Menor_rep')
    else:
        sys.exit(__doc__)
