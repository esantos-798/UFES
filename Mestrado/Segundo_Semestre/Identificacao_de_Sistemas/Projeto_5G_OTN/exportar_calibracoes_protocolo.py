"""
EXPORTADOR DO PROTOCOLO PARA O MATLAB
Gera, na pasta do projeto:
  - dados_cal_Ts{20,100}ms_s{5000..5019}.csv : 20 calibracoes saudaveis, 0-200 s
  - dados_calibracao_Ts{20,100}ms.csv        : copia da semente 5000 (inspecao no Ident)
  - dados_falha_Ts20ms_s9000.csv             : falha de 10% (9 Gbps) em t = 150 s, semente 9000
Colunas: tempo_s, trafego_u, atraso_y, ref_atraso_sem_ruido
"""
import pandas as pd
import script1_simulacao_fila as sim

SEEDS = range(5000, 5020)
COLS = ['tempo_s', 'trafego_u', 'atraso_y', 'ref_atraso_sem_ruido']

for ts_ms in (20, 100):
    sim.TS = ts_ms / 1000.0
    sim.T_TOTAL = 200.0
    sim.T_FALHA = 1e9
    sim.C_NORMAL = 10.0
    sim.C_FALHA = 10.0
    for s in SEEDS:
        d = sim.simular(s, com_falha=False)
        out = pd.DataFrame({c: d[c].values for c in COLS})
        out.to_csv(f'dados_cal_Ts{ts_ms}ms_s{s}.csv', index=False)
        if s == 5000:
            out.to_csv(f'dados_calibracao_Ts{ts_ms}ms.csv', index=False)
    print(f'Ts = {ts_ms} ms: {len(SEEDS)} calibracoes exportadas')

# Falha de 10% (9 Gbps) em t = 150 s, semente 9000, Ts = 20 ms (Parte B do passo 4)
sim.TS = 0.02
sim.T_TOTAL = 300.0
sim.T_FALHA = 150.0
sim.TIPO_FALHA = 'degrau'
sim.C_NORMAL = 10.0
sim.C_FALHA = 9.0
d = sim.simular(9000, com_falha=True)
pd.DataFrame({c: d[c].values for c in COLS}).to_csv('dados_falha_Ts20ms_s9000.csv', index=False)
print('Falha s9000 (9 Gbps em 150 s) exportada: dados_falha_Ts20ms_s9000.csv')

# Arquivos dados_simulacao_Ts{20,100}ms.csv (semente 42, falha 10->9 Gbps em t = 150 s, 300 s),
# os mesmos usados pelo script2 Python e lidos pelo passo3 MATLAB
for ts_ms in (20, 100):
    sim.TS = ts_ms / 1000.0
    sim.T_TOTAL = 300.0
    sim.T_FALHA = 150.0
    sim.TIPO_FALHA = 'degrau'
    sim.C_NORMAL = 10.0
    sim.C_FALHA = 9.0
    d = sim.simular(42, com_falha=True)
    out = pd.DataFrame({c: d[c].values for c in COLS})
    out.to_csv(f'dados_simulacao_Ts{ts_ms}ms.csv', index=False)
    print(f'dados_simulacao_Ts{ts_ms}ms.csv exportado (semente 42, falha em 150 s)')