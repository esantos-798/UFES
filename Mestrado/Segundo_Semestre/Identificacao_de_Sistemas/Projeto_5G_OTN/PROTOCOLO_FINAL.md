# Protocolo final de reexecução

Este documento fixa as regras da reexecução do projeto. Não muda durante a execução. Qualquer alteração exige registro explícito e nova rodada da etapa afetada.

## 1. Escopo

**Núcleo do artigo**
- Planta fluida, com Ts = 20 ms (caso principal) e Ts = 100 ms (contraste).
- Estimadores MQ, VI-1, VI-2, MQE e MQG, com validação em exemplos do material e Monte Carlo.
- RLS com λ, P₀ e passeio aleatório.
- Filtro de Kalman: exemplo do professor com Q e R, consistência e estimação de degrau.
- Detector CUSUM com reset, h = 220, e regra de decisão com APS.

**Fora do núcleo (apêndice ou limitação)**
- Planta de pacotes (OMNeT++): verificação de ordem de grandeza, sem novas simulações.
- Persistência (script 12) e CUSUM sem reset (script 13): descartados, citados em uma frase.
- Varredura de utilização e entrada binária (scripts 20 a 22): nota sobre o regime.

## 2. Protocolo de sementes e janelas

| Uso | Sementes | Duração | Observação |
|---|---|---|---|
| Calibração do modelo | 5000–5019 (20) | 0–60 s | parâmetros = mediana das 20 calibrações |
| Ajuste de Q_D e de parâmetros do degrau | 40100–40199 | 200 s | separadas do teste |
| Teste saudável (taxas de alarme) | 7000–7029 | 200 s | |
| Teste de falhas (FN e latência) | 9000–9029 | 200 s, falha em 100 s | |
| Longo saudável (taxa 1/dia) | 20000–20299 | 1 h cada | 300 h no total |
| Validação final da regra de decisão | 70000–70029 | 200 s | nunca usada no ajuste |
| Monte Carlo dos estimadores (script 2b) | 1000–1199 (200) | 100 s | registrado na etapa 2 |

Regra: uma semente nunca serve para ajuste e para teste ao mesmo tempo.

## 3. Ordem do modelo

Escolhida pelo AIC na calibração, e fixada para o período de amostragem:
- Ts = 100 ms: ARX(1,1,0).
- Ts = 20 ms: ARX(1,2,0).

## 4. Parâmetros fixos

- Capacidade: 10 Gbps. Falha: 9 Gbps (10%) e 9,5 Gbps (5%), em t = 100 s.
- Ruído de medição: 0,01 ms em y e 0,02 Gbps em u.
- R do Kalman: (0,01 ms)², ruído do sensor, conhecido por construção.
- Q do Kalman: σ² do resíduo da calibração.
- CUSUM: k_ref = 0,5, h = 220 no ponto de operação.
- T_max = 15 s. Dado externo a confirmar: G.7710 (2,5 s e 10,5 s).
- Troca de rota: 4,9 µs/km; Q_D = 10⁻⁷; TOL = 14 µs.

## 5. Etapas e critérios de avanço

| Etapa | Scripts | Critério para avançar |
|---|---|---|
| 1. Dados | script1 (Ts 20 e 100) | utilização ≈ 0,81; y médio ≈ 0,118 ms |
| 2. Identificação | script2, script2b, script6 | MQ em Ts 20 ms ≈ −0,13; VI/MQE/MQG ≈ −0,16; MA(1) com viés MQ ≈ +0,044 |
| 3. RLS | script2 | a₁ saudável ≈ −0,04 (100 ms), ≈ −0,10 (20 ms) |
| 4. Kalman | script9, script10 | cobertura ≈ 95% com R do sensor; lag-1 da inovação ≈ −0,3 |
| 5. Detector | script14, script15, script16 | h = 220: ≈ 0,8 alarme/dia; FN 0% em 10%; FN ≈ 2,5% em 5% |
| 6. Troca de rota | script17, script18, script19 | erro de degrau ≈ 3 µs em 100 µs; regra com TOL = 14 µs e 0% de falso alarme na validação |
| 7. Figuras e tabelas | script3 (rótulo corrigido) | cada número do artigo rastreado a um arquivo de saída |

Se uma etapa falhar no critério, para-se ali e investiga-se antes de seguir.

## 6. Limitações declaradas

Dados sintéticos. Ruídos escolhidos por construção. Entrada estocástica sem validação em tráfego real. Degrau de rota e APS ideais. Validade externa não testada.

## 7. Registro de alterações

- **Etapa 2 (02/12/2026):** script 2b passa a ler `dados_calibracao_Ts*.csv` (semente 5000) para a tabela ilustrativa. O modelo de referência é a mediana das 20 calibrações (`modelo_protocolo_Ts*.json`), com ordem AIC fixa por Ts. Monte Carlo registrado em sementes 1000–1199. Resultados da etapa 2 (Monte Carlo): Ts = 20 ms, MQ −0,132; VI-1 −0,159; VI-2 −0,164; MQE −0,159; MQG −0,154. Ts = 100 ms, MQ −0,030; VI-1 −0,032; VI-2 −0,031; MQE −0,032; MQG −0,032. Ambos dentro dos critérios. Validação MA(1) (script 6): MQ +0,044, VI e MQE −0,002.
- Observação: a mediana das calibrações em 20 ms dá a₁ = −0,103, e a semente 5000 isolada dá −0,127. A diferença é variabilidade entre sementes (dp ≈ 0,04), e não erro de implementação.
