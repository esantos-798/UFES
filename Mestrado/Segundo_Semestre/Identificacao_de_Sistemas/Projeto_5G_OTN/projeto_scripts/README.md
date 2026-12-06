# Reprodução do projeto: identificação caixa-preta do atraso de fila em nó OTN

Projeto de Identificação de Sistemas (UFES 2026). Este README descreve a ordem de execução, as dependências e os valores de referência para conferir a reprodução.

## 1. Ambiente

- Python 3.10 ou superior.
- Bibliotecas: `numpy`, `pandas`, `scipy`, `matplotlib` e `numba` (só para o script 8, modo réplica).
- Todos os scripts devem estar na mesma pasta, com os CSVs e JSONs gerados por eles.
- Os scripts que usam o modo `dataset` (script 8) precisam dos CSVs `runs.csv` e `queue.csv` exportados do OMNeT++ (pasta de sweeps).

## 2. Pontos a verificar antes de rodar

1. **Modelo de Ts = 20 ms.** A identificação usa o modelo da semente 42 (a₁ = −0,158). A detecção e o Kalman usam o modelo da semente 999 (a₁ = −0,045). Para o artigo, recomenda-se padronizar em uma semente de calibração separada e registrar a escolha.
2. **Bits do pacote eMBB.** O relatório cita 79,5 kbit. Os dados do OMNeT implicam cerca de 39 kbit. Confirmar no modelo antes de usar o modo `dataset` do script 8.
3. **Pasta de trabalho limpa.** Os scripts gravam resultados na pasta atual e dependem de arquivos gerados por outros. Rodar sempre em ordem.

## 3. Ordem de execução

| Passo | Script | Função | Saída principal |
|---|---|---|---|
| 1 | `script1_simulacao_fila.py 100` e `... 20` | gera dados da planta fluida | `dados_simulacao_Ts*.csv` |
| 2 | `script2_rls_arx.py 100` e `... 20` | ARX, não paramétrica, RLS | `modelo_arx_Ts*.json`, `dados_rls_Ts*.csv` |
| 3 | `script2b_estimadores_polarizacao.py 100` e `... 20` | MQ, VI, MQE, MQG e Monte Carlo | `grafico_estimadores_Ts*.png` |
| 4 | `script6_validacao_aguirre.py` | validação com exemplos do material | `grafico_validacao_aguirre.png` |
| 5 | `script4_varias_sementes.py 100` | 100 sementes | `resultados_varias_sementes_Ts*.csv` |
| 6 | `script5_varredura_Ts.py` | varredura de Ts (10 a 500 ms) | `resultados_varredura_Ts.csv` |
| 7 | `script3_kalman_deteccao.py 20` | Kalman de estado e de parâmetros | `grafico_kalman_deteccao_Ts*.png` |
| 8 | `script9_comparacao_QR.py` | Q e R do exemplo1c.m | `grafico_comparacao_QR_Ts*.png` |
| 9 | `script10_kalman_metodologia.py 100` e `... 20` | Kalman com testes de consistência | `fig1_kalman_QR_Ts*.png`, `fig2_consistencia_Ts*.png` |
| 10 | `script7_planta_pacotes.py` | planta de pacotes (parâmetros do artigo) | `grafico_planta_pacotes.png` |
| 11 | `script8_Ts_planta_pacotes.py dataset <pasta> 1.1 1 DelaySweep` | análise de Ts na planta de pacotes | saída no terminal |
| 12 | `script11_criterios_X_Tmax.py 20` | primeiro teste de X e T_max | saída no terminal |
| 13 | `script12_persistencia.py 20` | regra de persistência (descartada) | `compromisso_persistencia_Ts20ms.png` |
| 14 | `script14_cusum_reset_troca_rota.py` | CUSUM com reset e teste de troca | `curva_alarmes_latencia_reset.csv` |
| 15 | `script15_longa_saudavel.py 100` (e variantes 15b, 15c, 15d) | horas de regime saudável | `long_saude_*.csv` |
| 16 | `script16_falhas_h_altos.py 120` e `script16b_falhas_220.py 200` | latência e FN para falhas | `falhas_*.csv` |
| 17 | `script17_degrau_rota.py` | estimação do degrau de latência (Kalman de estado aumentado) | `degrau_rota_resultados.csv` |
| 18 | `script18_ajuste_QD.py` | ajuste de Q_D em seeds separadas | `ajuste_QD_resultados.csv` |
| 19 | `ETAPA=ajuste script19_decisao_combinada.py`, depois `ETAPA=teste TOL=14 script19_decisao_combinada.py` | regra de decisão (APS) | `decisao_teste_resultados.csv` |

**Observação sobre tempo.** O script 15 leva cerca de 10 minutos para 100 horas simuladas. O script 19 com 100 seeds de ajuste leva alguns minutos. Em ambientes com limite de execução, rodar em lotes com retomada (os scripts 15 e 16 salvam o progresso por rodada).

## 4. Valores de referência

Use estes números para conferir se a reprodução está correta.

**Identificação**
- Ts = 100 ms, ARX(1,1,0): a₁ = −0,183, b₁ = 0,120, σ² do resíduo = 2,03·10⁻³ ms².
- Ts = 20 ms, ARX(1,2,0) (semente 42): a₁ = −0,158, b = (0,109; 0,006).
- Ts = 100 ms, 100 sementes: mediana de a₁ = −0,031 (IQR −0,055 a −0,012). Modelo estático em 90% das sementes.

**Estimadores (Monte Carlo, 200 realizações, Ts = 20 ms)**
- MQ: a₁ = −0,132. VI-1, VI-2, MQE e MQG: entre −0,154 e −0,164.

**Validação com exemplos do material (N = 500, 400 realizações, a = 0,7)**
- Erro MA(1): MQ viés +0,044 (limite teórico 0,745; média simulada 0,744). VI e MQE: −0,002.
- Erro AR(1): MQE e VI-1 permanecem polarizados (+0,130 e +0,116). VI-2 e MQG: próximos de zero.

**RLS**
- Ts = 100 ms, λ = 0,98: a₁ saudável = −0,041; após falha = −0,472.
- Ts = 100 ms, desvio de a₁ por λ: 0,135 (0,95), 0,078 (0,98), 0,047 (0,99).

**Kalman**
- Q e R calibrados (Q = σ², R = (0,01 ms)²): cobertura de ±2 desvios de 95,4% (Ts = 100 ms) e 95,8% (Ts = 20 ms).
- Inovação normalizada: NIS médio ≈ 2,2 e autocorrelação no lag 1 de −0,37 (100 ms) e −0,27 (20 ms). Não é branca, o que indica erro colorido.

**Planta de pacotes (OMNeT++, réplicas de 10 s)**
- p99 do tempo de fila do URLLC: 230 µs (SR4 = 1,1 Gbps) e 127 µs (1,2 Gbps).
- Autocorrelação lag 1 em Ts = 1 ms: +0,12 a +0,15. Em Ts ≥ 5 ms, próximo de zero.

**Detecção (plano A)**
- CUSUM com reset, h = 220: 0,84 alarme falso por dia (IC 95%: 0,34 a 1,74) em 199 horas saudáveis.
- Falhas de 10%: FN 0% (0/200), latência mediana 1,3 s.
- Falhas de 5%: FN 2,5% (5/200), latência mediana 7,2 s, p90 12 s.

**Troca de rota (plano B)**
- Degrau de 100 µs, estimação em +30 s (Q_D = 10⁻⁷): erro mediano de cerca de 3 µs. Desvio de cerca de 6,7 µs.
- Degrau de 10 µs: erro mediano de 2,7 µs, desvio de 5 a 7 µs.
- Regra de decisão, TOL = 14 µs, seeds de validação 70000 a 70029: alarme falso em 0% das 60 trocas; alarme em 100% das degradações de 10% e 96,7% das de 5%.

## 5. Saídas esperadas

Cada script imprime um resumo no terminal e grava figuras (`.png`) e tabelas (`.csv`) com o nome do cenário (sufixo `_Ts100ms` ou `_Ts20ms`). Se algum valor da seção 4 não reproduzir, verifique primeiro o item 2 (modelo de Ts = 20 ms e bits do eMBB) antes de concluir que o código está errado.

## 6. Limitações conhecidas

- Dados simulados, com ruído de medição branco conhecido por construção.
- Modelo identificado em uma única semente de calibração.
- Degrau de rota conhecido por construção, APS ideal.
- Planta de pacotes com uma configuração (eMBB periódico, carga constante por réplica).
- Os valores de falso negativo com 120 a 200 rodadas têm intervalos de confiança amplos.
