# Identificação caixa-preta do atraso de enfileiramento em um nó de transporte OTN para redes 5G: efeito do período de amostragem e da polarização dos mínimos quadrados

*Rascunho v0.3. Título provisório (definir por último, conforme as diretrizes). Atualizado com as duas plantas (fluida e de pacotes) e com a estimação recursiva (RLS).*

> **Estado do rascunho.** Seções 1 a 4, 6 e 7 atualizadas com duas camadas de planta (fluida e OMNeT++) e com a estimação recursiva. Pendentes: Seção 5 (filtro de Kalman e detecção de falhas, em elaboração); verificação espectral da componente periódica na planta de pacotes; síntese das referências [2] e [3]; diagrama de blocos (Figura 1) e inserção das figuras; referência da aula de RLS como [6]; revisão do Resumo/Abstract depois de fechar a Conclusão; referências marcadas com [verificar].

## Resumo

O atraso de enfileiramento em nós de transporte compartilhados condiciona o cumprimento do SLA de 1 ms dos serviços URLLC em redes 5G com RAN desagregada. Os limites de pior caso do cálculo de rede não fornecem, porém, um modelo do atraso a partir de grandezas medidas em operação. Este trabalho identifica, como caixa-preta, a relação entre a taxa média de tráfego (entrada) e o atraso médio de fila (saída) de um nó OTN em duas plantas simuladas, uma fila fluida e a rede de pacotes do artigo de referência (OMNeT++, escalonador WRR), combinando identificação não paramétrica e modelos ARX estimados por mínimos quadrados (MQ), variáveis instrumentais (VI), MQ estendido (MQE) e MQ generalizado (MQG), sem redes neurais. Os estimadores foram validados em exemplos de referência com parâmetros conhecidos (o MQ apresenta viés de +0,044 em um erro MA(1), contra −0,002 em VI e MQE). Na planta fluida, o atraso é um ganho estático com Ts = 100 ms (modelo estático escolhido em 90% de 100 sementes), enquanto com 20 ms surge dinâmica de primeira ordem (a₁ ≈ −0,16, constante de tempo de cerca de 10 ms) e o MQ subestima |a₁| em aproximadamente 0,025 em relação a VI, MQE e MQG. Na planta de pacotes, o atraso médio de fila é praticamente branco com Ts de 5 ms ou mais e só mostra memória fraca com 1 a 2 ms. O período de amostragem decide, portanto, se a dinâmica é identificável, e o resultado depende da planta. Os resultados baseiam-se em dados simulados.

**Palavras-chave:** identificação de sistemas; ARX; mínimos quadrados; variáveis instrumentais; URLLC; OTN; atraso de fila.

## Abstract

Queueing delay at shared transport nodes determines whether the 1 ms URLLC target can be met in disaggregated 5G RANs. Network-calculus bounds give worst-case guarantees, but not a model of the delay driven by measured quantities. This work identifies, as a black box, the relation between the average traffic rate (input) and the average queueing delay (output) of an OTN node in two simulated plants, a fluid queue and the packet-level network of the reference paper (OMNeT++, WRR scheduler), combining nonparametric identification with ARX models estimated by least squares (LS), instrumental variables (IV), extended LS (ELS) and generalized LS (GLS), without neural networks. The estimators were validated on reference examples with known parameters (LS is biased by +0.044 under MA(1) errors, against −0.002 for IV and ELS). In the fluid plant, the delay behaves as a static gain with a 100 ms sampling period (a static model is selected in 90% of 100 seeds), while with 20 ms first-order dynamics appear (a₁ ≈ −0.16, time constant of about 10 ms) and LS underestimates |a₁| by roughly 0.025 relative to IV, ELS and GLS. In the packet plant, the mean queueing delay is practically white for sampling periods of 5 ms or more, and only weak memory appears at 1 to 2 ms. The sampling period therefore determines whether the dynamics are identifiable, and the outcome depends on the plant. The results rely on simulated data.

## 1. Introdução

A comercialização das redes 5G e o início do paralelo com o 6G mantêm a latência no centro da agenda de pesquisa. Serviços de comunicação ultraconfiável e de baixa latência (URLLC), como o controle de robôs em automação industrial, exigem atrasos fim a fim da ordem de 1 ms [1]. Em redes de acesso de rádio desagregadas (RU, DU e CU), esse requisito deve ser cumprido sobre uma rede de transporte compartilhada entre fatias de serviço, como URLLC e eMBB. Nessa rede, cada nó forma filas, e o atraso de fila de todos os nós ao longo do caminho soma-se ao atraso total [1]. Neste trabalho, o nó de transporte considerado é um nó OTN.

No trabalho de referência, Rocha et al. formulam um problema de alocação de recursos em que o atraso fim a fim é limitado por cálculo de rede determinístico, com curva de chegada α(t) = ρt + σ e curva de serviço β(t) = R[t − T]⁺, o que resulta em d_max = T + σ/R para um fluxo em um nó [1]. Esse limite entra como restrição de um problema de otimização do lucro da operadora, e simulações em OMNeT++ não registram violações do SLA de 1 ms [1]. Raftopoulos et al. tratam o fatiamento com garantia de latência em O-RAN com SLAs variantes no tempo por aprendizado por reforço profundo [2], e Zacarias et al. tratam o fatiamento ótimo para URLLC em redes de campus [3]. [Completar a síntese de [2] e [3] após a leitura dos textos.]

Essas abordagens dimensionam ou alocam recursos a partir de parâmetros conhecidos das curvas de chegada e de serviço. Em operação, entretanto, o gerente da rede observa apenas contadores de tráfego e medidas de atraso. Surge assim a necessidade de um modelo do atraso em função da carga, obtido dos dados e atualizável, que sirva de base para o monitoramento. Dois problemas práticos aparecem ao se construir esse modelo: (i) qual período de polling de gerência permite enxergar a dinâmica da fila, e (ii) se o estimador de mínimos quadrados, o mais usado, é confiável quando o erro da equação é colorido, como ocorre em filas.

As hipóteses são as seguintes. **H1:** com polling lento, o atraso médio é uma função quase estática da taxa média de tráfego. **H2:** com polling suficientemente rápido, a dinâmica da fila torna-se identificável em um modelo ARX de baixa ordem, e a escala de Ts necessária depende da planta. **H3:** quando há dinâmica identificável, o MQ é polarizado, e estimadores que tratam o erro colorido (VI, MQE e MQG) corrigem a polarização.

O objetivo é identificar, como caixa-preta e sem redes neurais, o atraso de fila de um nó OTN a partir da taxa de tráfego, e avaliar o efeito do período de amostragem e da escolha do estimador em duas plantas simuladas. Os principais resultados são: (a) a validação dos estimadores contra exemplos de referência, em que o comportamento descrito nas aulas é reproduzido; (b) a caracterização do período de amostragem como variável de projeto, com transição entre modelo estático e dinâmico entre 100 ms e 20 ms na planta fluida, e memória fraca só com Ts de 1 a 2 ms na planta de pacotes; (c) a evidência de polarização do MQ em 20 ms na planta fluida, com VI, MQE e MQG concordando entre si.

A Seção 2 resume a fundamentação (mínimos quadrados, variáveis instrumentais, MQE, MQG e estimação recursiva), a Seção 3 descreve as plantas simuladas e o protocolo, a Seção 4 apresenta os resultados, incluindo a estimação recursiva, a Seção 5 trata do filtro de Kalman e da detecção de falhas, a Seção 6 discute as limitações e a Seção 7 conclui.

## 2. Fundamentação teórica

**Modelo ARX.** Adota-se a convenção das aulas, A(q)y(k) = B(q)u(k) + e(k), com A(q) = 1 + a₁q⁻¹ + … + a_na q⁻na. Assim, y(k) = −a₁y(k−1) − … − a_na y(k−na) + b₁u(k−nk) + … + e(k), ou y(k) = ψᵀ(k−1)θ + e(k), com ψ = [−y(k−1) … u(k−nk) …]ᵀ e θ = [a₁ … b₁ …]ᵀ. Nesta convenção, o polo do modelo de primeira ordem é z = −a₁.

**Mínimos quadrados e consistência.** O estimador de MQ é θ̂_MQ = (ΨᵀΨ)⁻¹Ψᵀy, que pode ser escrito como θ̂_MQ = θ + R_ψ⁻¹ (1/N) Σ ψ(k−1)e(k), com R_ψ = (1/N) Σ ψψᵀ. A convergência para θ exige que R_ψ seja não singular (entrada persistentemente excitante) e que a soma (1/N) Σ ψ(k−1)e(k) tenda a zero, o que ocorre se e(k) for ruído branco, ou se u(k) e e(k) forem independentes e não houver regressores de saída. Quando o erro é colorido e há regressor de saída, o MQ é polarizado.

**Estimadores que corrigem a polarização.** Os estimadores de variáveis instrumentais (VI) usam θ̂_VI = (ZᵀΨ)⁻¹Zᵀy, em que os instrumentos Z devem ser correlacionados com os regressores e pouco correlacionados com o erro. O MQ estendido (MQE) inclui os resíduos como regressores do ruído, o que equivale a estimar um modelo ARMAX por regressão pseudolinear iterativa. O MQ generalizado (MQG) filtra y e u por um filtro descorrelacionador D′(q) estimado a partir dos resíduos e reaplica o MQ. O MQE supõe erro do tipo média móvel, enquanto o MQG modela o erro como autorregressivo.

### 2.1 Mínimos quadrados recursivos

Para o modelo linear nos parâmetros, y(k) = ψᵀ(k−1)θ + e(k), o estimador de mínimos quadrados em lote é θ̂_N = [Ψ̄ᵀΨ̄]⁻¹Ψ̄ᵀY. A forma recursiva atualiza θ̂ a cada nova amostra sem reinverter a matriz de covariância P, usando o lema de inversão de matrizes. Para uma nova amostra k, o ganho é K_k = P_{k−1}ψ(k−1) / (λ + ψᵀ(k−1)P_{k−1}ψ(k−1)), e o estimador e a covariância são atualizados por θ̂_k = θ̂_{k−1} + K_k [y(k) − ψᵀ(k−1)θ̂_{k−1}] e P_k = (P_{k−1} − K_k ψᵀ(k−1)P_{k−1}) / λ. O termo entre colchetes é a inovação, ou seja, o erro de predição de um passo no instante k. O ganho é proporcional a P_k: quanto menores os valores da diagonal de P, maior a confiança nas estimativas.

O fator de esquecimento λ, com 0,95 ≤ λ ≤ 0,99, dá às observações passadas o peso λ^(k−i), o que corresponde a mínimos quadrados ponderados com pesos que decaem exponencialmente. Esse mecanismo permite acompanhar variações lentas dos parâmetros.

Em sistemas variantes no tempo, P_k tende a zero à medida que o estimador converge, e o ganho também, de modo que o estimador deixa de se corrigir. Para evitar isso, adota-se a previsão P⁻_k = P_k + Q_k, com Q_k = q·I, o que equivale a modelar os parâmetros como passeio aleatório. Com essa escolha, o RLS coincide com o filtro de Kalman aplicado aos parâmetros, em que Q é a covariância do passeio aleatório.

## 3. Materiais e métodos

### 3.1 Planta fluida (banco de testes de identificação)

A planta é uma fila fluida simulada com passo interno de 1 ms. A taxa instantânea de chegada é a soma de uma média de 8,2 Gbps, de uma componente lenta (processo AR(1) com desvio de 0,25 Gbps e correlação de 2 s) e de microrrajadas brancas por passo (desvio de 3 Gbps). O backlog evolui por b[n+1] = max(0, b[n] + (u[n] − C)Δt), e o atraso é b/C. A capacidade é de 10 Gbps (utilização de 0,82). Em t = 150 s ela cai para 9 Gbps; os resultados deste artigo usam apenas janelas saudáveis, anteriores à falha, e a falha é tratada na Seção 5. Dessa planta, a identificação enxerga somente duas séries amostradas com período Ts: a taxa média de tráfego u[k] (Gbps) e o atraso médio y[k] (ms), este com ruído de medição de 0,01 ms. A Tabela 1 resume os parâmetros, e a Figura 1 esquematiza o arranjo.

**Tabela 1.** Parâmetros da planta simulada.

| Parâmetro | Valor |
|---|---|
| Passo interno da planta | 1 ms |
| Capacidade normal / após falha | 10 Gbps / 9 Gbps (falha em 150 s) |
| Tráfego médio (utilização) | 8,2 Gbps (0,82) |
| Componente lenta do tráfego | AR(1), desvio 0,25 Gbps, correlação 2 s |
| Microrrajadas | brancas por passo, desvio 3 Gbps |
| Ruído de medição | 0,01 ms em y; 0,02 Gbps em u |
| Janela de estimação | primeiros 100 s (1.000 amostras em 100 ms; 5.000 em 20 ms) |

*[Figura 1: diagrama de blocos do arranjo (tráfego → nó OTN simulado → medidas u e y amostradas com período Ts → identificação). A produzir.]*

**Figura 1.** Arranjo experimental: a planta é uma caixa-preta e só u e y chegam aos estimadores.

### 3.2 Planta de pacotes (OMNeT++)

Como verificação de ordem de grandeza, usa-se a rede Menor do material suplementar de [1] (OMNeT++ 6.0.3 e INET 4.4.2): oito filas, quatro URLLC e quatro eMBB, servidas por um escalonador WRR por pacote em um servidor de taxa SR4. As fontes URLLC passam por token buckets com período de 1 ms, e os pacotes eMBB entregues são idênticos entre sementes, o que indica fontes eMBB periódicas. A carga ofertada é de cerca de 100 Mbps de URLLC e 950 Mbps de eMBB, e a utilização é fixada pela taxa de serviço (SR4 = 1,1 Gbps: ρ ≈ 0,96; SR4 = 1,2 Gbps: ρ ≈ 0,88). O modelo publicado exigiu três correções: um parâmetro do arquivo de configuração descartado sem aviso no INET 4.4, a ordem dos gates do WRR diferente da ordem das filas e o fato de o escalonador do INET contar pacotes, e não bytes. Foram geradas 5 réplicas de 10 s por taxa, descartando-se os primeiros 10% de cada uma (transitório da fila partindo vazia). O sinal de saída é o tempo de fila no escalonador, e não o atraso fim a fim, que é dominado pelos token buckets (cerca de 2 ms).

### 3.3 Cenários de amostragem e protocolo

O período de polling Ts é a variável de estudo. Na planta fluida, os dois cenários principais são Ts = 100 ms (polling lento) e Ts = 20 ms (polling rápido), com uma varredura de 10 a 500 ms; na planta de pacotes, Ts varia de 1 a 50 ms. A validação dos estimadores usa os exemplos do material de referência, y(k) = a y(k−1) + b u(k−1) + e(k) com a = 0,7, b = 0,5, N = 500 e 400 realizações, com erros branco, MA(1), AR(1) e ruído de observação. Na planta fluida, a comparação de estimadores usa 200 rodadas saudáveis independentes de 100 s por cenário, e a escolha de ordem usa 100 sementes por cenário (40 por valor de Ts na varredura). Na planta de pacotes, o atraso médio de fila por intervalo é calculado com o instante de chegada de cada pacote, e a entrada é a carga ofertada total no intervalo.

### 3.3.1 Identificação não paramétrica e escolha de ordem

A resposta ao impulso é estimada por um FIR de 41 defasagens por MQ (solução de Wiener-Hopf, adequada à entrada colorida) com intervalo de confiança de 95%, e a resposta em frequência pela razão entre os espectros cruzado e próprio (Welch). Para a escolha da ordem, comparam-se modelos com na de 0 a 3, nb de 1 a 3 e nk em {0, 1} pelo critério AIC, escolhendo-se o modelo mais simples dentro de 2 unidades do menor AIC.

### 3.4 Procedimento de inicialização e regularização do RLS

Como o processo é desconhecido, o RLS é inicializado com θ₀ = 0 e P₀ = 10⁴·I, valor dentro da faixa 10³·I ≤ P₀ ≤ 10⁷·I recomendada para processos desconhecidos. O passeio aleatório usa q = 10⁻⁶. Não se impõe limite ao traço de P: a versão anterior limitava o traço a 3, como salvaguarda numérica, e esse limite foi substituído pelo passeio aleatório.

## 4. Resultados

### 4.1 Validação dos estimadores

Os estimadores foram implementados e testados primeiro em sistemas com parâmetros conhecidos (Tabela 2). Com erro branco, todos são não polarizados, e com erro MA(1) o MQ apresenta viés de +0,044 em a, valor que coincide com o limite teórico de 0,745 (média simulada de 0,744), enquanto VI e MQE o eliminam. Com erro AR(1), o MQE e a VI com instrumento baseado em ŷ_MQ permanecem polarizados, e a VI com instrumentos só de entrada e o MQG não. Esse comportamento reproduz o descrito nas aulas, e dá confiança para usar os estimadores na planta.

**Tabela 2.** Viés do parâmetro a (valor verdadeiro 0,7; N = 500; 400 realizações).

| Caso | MQ | VI-1 | VI-2 | MQE | MQG |
|---|---|---|---|---|---|
| Erro branco | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| Erro MA(1), c = 0,8 | +0,044 | −0,002 | −0,002 | −0,002 | −0,018 |
| Erro AR(1), 0,8 | +0,159 | +0,116 | −0,003 | +0,130 | −0,007 |
| Ruído de observação (σ² = 0,01) | −0,014 | 0,000 | 0,000 | 0,000 | −0,004 |

*[Figura 2: histogramas do caso MA(1). Arquivo: grafico_validacao_aguirre.png.]*

**Figura 2.** Histogramas das estimativas de a e b no caso de erro MA(1): o MQ desloca-se em a, enquanto VI e MQE centram-se no valor verdadeiro.

### 4.2 Polling lento (Ts = 100 ms): a planta é um ganho estático

A Figura 3 mostra os dados de um cenário representativo e a Figura 4 as respostas não paramétricas. Em Ts = 100 ms, a resposta ao impulso cai a praticamente zero após uma amostra, e o ganho estático é de cerca de 0,12 ms/Gbps. Em 100 sementes, a mediana de a₁ é de −0,031 (intervalo interquartil de −0,055 a −0,012) e a de b₁ é de 0,122 (de 0,115 a 0,128), e o AIC escolhe o modelo estático (na = 0) em 90% das sementes, contra 7% para ARX(1,1,0). A rodada ilustrativa inicial (semente 42), com a₁ = −0,183, é a mais extrema das 100: um episódio de tráfego alto perto de t = 22 s desloca a estimativa, e por isso os resultados principais são apresentados pela distribuição das sementes.

*[Figura 3: dados da planta, Ts = 100 ms e 20 ms. Arquivos: grafico_simulacao_Ts100ms.png e grafico_simulacao_Ts20ms.png.]*

**Figura 3.** Taxa de tráfego e atraso medidos nos dois cenários de amostragem.

*[Figura 4: identificação não paramétrica. Arquivos: grafico_nao_parametrico_Ts100ms.png e grafico_nao_parametrico_Ts20ms.png.]*

**Figura 4.** Resposta ao impulso (FIR por MQ com IC de 95%), resposta ao degrau e resposta em frequência, comparadas com o ARX escolhido: em 100 ms o sistema é quase estático, e em 20 ms o FIR e o ARX(1,2,0) coincidem, com g(0) ≈ 0,11 e g(1) ≈ 0,02 ms/Gbps (leitura do gráfico).

### 4.3 Efeito do período de amostragem

A Tabela 3 mostra que a dinâmica só se torna identificável para Ts de 20 ms ou menos. Para Ts de 10 e 20 ms, o AIC escolhe um modelo dinâmico em todas as sementes, enquanto em 500 ms nenhuma semente o escolhe. A constante de tempo equivalente do polo discreto, de cerca de 7 a 10 ms, é compatível com a escala de milissegundos da fila; para Ts de 50 ms ou mais ela é inferior ou comparável a Ts e não é confiável como estimativa física. Há assim um compromisso: com Ts menor, a dinâmica é identificável, mas a premissa de polling de 10 a 20 ms é exigente para a gerência de rede (seria telemetria em streaming).

**Tabela 3.** Efeito de Ts (40 sementes por valor; janela de estimação de 100 s).

| Ts | a₁ (mediana) | Modelo dinâmico escolhido | Constante de tempo equivalente |
|---|---|---|---|
| 10 ms | −0,247 | 40/40 | cerca de 7 ms |
| 20 ms | −0,124 | 40/40 | cerca de 10 ms |
| 50 ms | −0,044 | 19/40 | cerca de 16 ms |
| 100 ms | −0,022 | 5/40 | cerca de 26 ms |
| 200 ms | −0,017 | 3/40 | cerca de 49 ms |
| 500 ms | −0,023 | 0/40 | - |

*[Figura 5: efeito de Ts. Arquivo: grafico_varredura_Ts.png.]*

**Figura 5.** Mediana e intervalo interquartil de a₁ e fração de sementes com modelo dinâmico escolhido, em função de Ts.

### 4.4 Polarização do MQ em Ts = 20 ms

Em Ts = 100 ms, as médias de MQ, VI, MQE e MQG coincidem (a₁ = −0,03 em todos), e a diferença entre estimadores é menor que um décimo do desvio. Em Ts = 20 ms, o resultado muda (Tabela 4 e Figura 6). A média do MQ é de −0,132, enquanto VI-1, VI-2, MQE e MQG dão entre −0,154 e −0,164, e os quatro concordam entre si. A diferença, de cerca de 0,025 (aproximadamente 17% de |a₁|), é de cerca de um desvio-padrão do estimador por realização e é consistente em todo o conjunto. Por outro lado, b₁ não muda (0,110 no MQ e 0,109 nos demais). Como VI-1 e MQE ficam polarizados quando o erro é autorregressivo (Tabela 2) e aqui coincidem com VI-2 e MQG, o padrão é o de um erro do tipo média móvel. Além disso, o MQ subestima |a₁|, o oposto do exemplo de referência com c = +0,8, o que sugere coeficiente de média móvel negativo, coerente com a autocorrelação negativa do resíduo no lag 1 observada nos dados.

**Tabela 4.** Média ± desvio de a₁ nas 200 realizações.

| Estimador | Ts = 100 ms | Ts = 20 ms |
|---|---|---|
| MQ | −0,030 ± 0,030 | −0,132 ± 0,030 |
| VI-1 | −0,032 ± 0,041 | −0,159 ± 0,026 |
| VI-2 | −0,031 ± 0,040 | −0,164 ± 0,027 |
| MQE | −0,032 ± 0,041 | −0,159 ± 0,026 |
| MQG | −0,032 ± 0,040 | −0,154 ± 0,026 |

*[Figura 6: histogramas de a₁ e b₁ nas 200 realizações. Arquivo: grafico_estimadores_Ts20ms.png.]*

**Figura 6.** Histogramas das estimativas em Ts = 20 ms: a distribuição do MQ em a₁ fica deslocada em relação à das demais.

### 4.5 Incerteza dos parâmetros

O erro-padrão dado por σ²(ΨᵀΨ)⁻¹, válido para erro branco e homocedástico, subestima o desvio observado no Monte Carlo. Em Ts = 100 ms (rodada ilustrativa), a fórmula dá 0,023 para a₁ e 0,004 para b₁, contra desvios de 0,030 e 0,010 nas 200 realizações; em Ts = 20 ms, a razão para a₁ é de cerca de 2,8. O resíduo tem caudas pesadas (curtose de cerca de 34 na rodada ilustrativa) e variância dependente do estado da fila. Assim, a incerteza dos parâmetros deve ser reportada pelo Monte Carlo.

### 4.6 Planta de pacotes (OMNeT++)

Com réplicas de 10 s, em regime permanente, o p99 do tempo de fila do URLLC é de 230 µs em SR4 = 1,1 Gbps e 127 µs em 1,2 Gbps, contra 287 µs e 143 µs nas réplicas de 0,5 s, que superestimavam a cauda por incluírem o transitório inicial. O intervalo de confiança de 95% com cinco sementes é da ordem de 1 µs. O p99 do eMBB fica em cerca de 80 e 71 µs, e o atraso fim a fim em cerca de 2 ms nas duas taxas. Para a identificação, a Tabela 5 reúne o coeficiente a₁ do MQ e a autocorrelação no lag 1 do atraso médio de fila por intervalo de polling.

**Tabela 5.** a₁ (MQ) e autocorrelação no lag 1 de y na planta de pacotes (mediana de 5 réplicas de 10 s; N de estimação de 6.029 amostras em 1 ms a 119 em 50 ms).

| Ts | SR4 = 1,1 Gbps (a₁ / lag 1) | SR4 = 1,2 Gbps (a₁ / lag 1) |
|---|---|---|
| 1 ms | −0,135 / +0,118 | −0,146 / +0,146 |
| 2 ms | −0,104 / +0,108 | −0,068 / +0,047 |
| 5 ms | −0,034 / +0,029 | −0,044 / +0,042 |
| 10 ms | −0,031 / +0,047 | −0,137 / +0,147 |
| 20 ms | +0,019 / +0,007 | −0,002 / +0,012 |
| 50 ms | +0,183 / −0,167 | +0,343 / −0,386 |

A memória é fraca: em Ts = 1 ms, a autocorrelação é de +0,12 e +0,15, ou seja, explica de 1% a 2% da variância, e em 5 ms ela já cai para +0,03 a +0,04. Em 20 ms, é praticamente nula. Em 10 ms (apenas em 1,2 Gbps) e em 50 ms, porém, os valores voltam a se afastar de zero, e em 50 ms com sinal negativo e faixa estreita entre réplicas. Memória de fila não alterna de sinal com Ts, o que sugere uma componente periódica determinística, provavelmente das fontes eMBB regulares; essa hipótese ainda não foi verificada por análise espectral, e em 50 ms há só 119 amostras. Assim, na planta de pacotes, o atraso médio de fila é praticamente branco para Ts de 5 ms ou mais, e só com Ts de 1 a 2 ms aparece memória fraca. A H1 é sustentada, enquanto a H2 fica restrita à planta fluida: a dinâmica identificável em 20 ms (Seção 4.3) não foi reproduzida nos dados do OMNeT++. As plantas divergem quanto à escala da memória, e isso é discutido na Seção 6.

### 4.7 Estimação recursiva (RLS)

Na janela de validação saudável, o RLS com λ = 0,98 segue o MQ em lote na fase saudável e se desloca para o novo regime após a falha. Em Ts = 100 ms (ARX(1,1,0)), a média de a₁ é de −0,041 em regime saudável e de −0,472 após a falha, e a de b₁ é de 0,107 e 0,786, respectivamente. Em Ts = 20 ms (ARX(1,2,0)), a média de a₁ é de −0,104 em regime saudável e de −0,563 após a falha.

**Tabela 6.** Sensibilidade ao fator de esquecimento (Ts = 100 ms). Desvio-padrão de θ̂ na janela de validação saudável.

| λ | Desvio de a₁ | Desvio de b₁ | Ajuste de 1 passo |
|---|---|---|---|
| 0,95 | 0,135 | 0,022 | 22,5% |
| 0,98 | 0,078 | 0,013 | 24,1% |
| 0,99 | 0,047 | 0,009 | 24,5% |

O aumento de λ reduz a variância dos estimadores, mas torna a resposta a mudanças mais lenta. Esse é o compromisso clássico entre rastreamento e variância. Com P₀ = 10⁴·I e o passeio aleatório, a estimativa não diverge, mesmo na janela de excitação fraca do início da série.

**Tabela 7.** Mesmo teste com Ts = 20 ms (ARX(1,2,0)), λ = 0,98.

| Estimador | a₁ | b₁ | b₂ |
|---|---|---|---|
| MQ em lote (estimação) | −0,158 | 0,109 | 0,006 |
| RLS, saudável (validação) | −0,104 | 0,101 | 0,002 |
| RLS, pós-falha | −0,563 | 0,431 | 0,101 |

## 5. Filtro de Kalman e detecção de falhas [pendente]

*Esta seção será escrita após a aula sobre o filtro de Kalman. Conteúdo previsto: filtro de estado na notação da disciplina, interpretação do filtro como identificador recursivo (relação com o RLS), uso da inovação para detecção da perda de capacidade e avaliação em várias sementes (latência e falsos alarmes).*

## 6. Discussão

Os resultados formam duas camadas. Na planta fluida, quase saturada, a memória do atraso é visível com polling de 20 ms ou menos, e o MQ é polarizado nesse regime. Na planta de pacotes, a memória é fraca e só aparece em 1 a 2 ms, e acima de 5 ms o atraso médio de fila é praticamente branco. A divergência não é um defeito de uma das plantas: a fluida abstrai o escalonamento por pacote e as fontes periódicas, e atribui ao backlog uma memória lenta que, provavelmente, o escalonador WRR por pacote não reproduz. Por isso o resultado sobre Ts deve ser lido como dependente da planta, e não como propriedade geral de um nó OTN. A primeira versão do estudo, com uma única semente e Ts = 100 ms, sugeria um ARX(1,1,0) que a análise em várias sementes não sustenta, e as réplicas de 0,5 s do OMNeT++ superestimavam o p99 e a memória por causa do transitório inicial. Quanto à polarização, a evidência em 20 ms na planta fluida é a concordância de três métodos que corrigem o erro colorido, não a comparação com um valor verdadeiro, que não existe porque a planta não é um ARX exato.

Há limitações importantes. Primeiro, todos os dados são simulados: a planta fluida não tem pacotes, e a de pacotes usa uma única configuração do modelo (eMBB periódico, carga constante em cada réplica), de modo que a relação entre entrada e saída é pouco testada; seria necessária uma variação de carga ou de taxa dentro da própria simulação. Segundo, réplicas de 10 s limitam as conclusões a Ts de até cerca de 100 ms, e as estimativas em 50 ms têm poucas amostras. Terceiro, o erro não é gaussiano nem homocedástico, de modo que as fórmulas de covariância dos estimadores não se aplicam diretamente. Quarto, o AIC com parcimônia é sensível a episódios raros nos dados, como mostra a semente ilustrativa. Quinto, a avaliação cobre apenas a identificação em janelas saudáveis.

## 7. Conclusão e trabalhos futuros

Este trabalho identificou, sem redes neurais, a relação entre taxa de tráfego e atraso de fila de um nó OTN em duas plantas simuladas, e mostrou que o período de amostragem decide se há dinâmica identificável, com resultado que depende da planta. Na planta fluida, quase saturada, o atraso é um ganho estático de cerca de 0,12 ms/Gbps com Ts = 100 ms e tem dinâmica de primeira ordem (constante de tempo de cerca de 10 ms) com Ts = 20 ms. Na planta de pacotes (OMNeT++, réplicas de 10 s), o atraso médio de fila é praticamente branco com Ts de 5 ms ou mais e só mostra memória fraca (a₁ de −0,10 a −0,15) com Ts de 1 a 2 ms, em parte com estrutura periódica. Os estimadores foram validados em exemplos de referência e, na planta fluida em 20 ms, o MQ subestima |a₁| em cerca de 0,025 em relação a VI, MQE e MQG, que concordam entre si. A incerteza dos parâmetros deve vir de Monte Carlo, pois a fórmula de erro branco a subestima. Como trabalhos futuros, planejam-se a inclusão do filtro de Kalman e da detecção de falhas (Seção 5), a verificação espectral da componente periódica, réplicas com variação de carga ou de taxa dentro da simulação e a comparação com os limites de cálculo de rede de [1].

## Referências

[1] F. G. C. Rocha, G. M. F. de Almeida, K. V. Cardoso, C. B. Both e J. F. de Rezende, Optimal Resource Allocation with Delay Guarantees for Network Slicing in Disaggregated RAN, arXiv:2305.17321v2, 2023.

[2] R. Raftopoulos, S. D'Oro, T. Melodia e G. Schembra, DRL-based Latency-Aware Network Slicing in O-RAN with Time-Varying SLAs, em 2024 International Conference on Computing, Networking and Communications (ICNC), pp. 737-743, IEEE, 2024.

[3] I. Zacarias, F. Carpio, A. C. Drummond e A. Jukan, Optimum Network Slicing for Ultra-Reliable Low Latency Communication (URLLC) Services in Campus Networks. [verificar: o identificador arXiv e o ano da proposta são incompatíveis.]

[4] L. A. Aguirre, Introdução à Identificação de Sistemas, material de referência da disciplina. [verificar edição e dados bibliográficos.]

[5] J.-Y. Le Boudec e P. Thiran, Network Calculus: A Theory of Deterministic Queuing Systems for the Internet, Springer, 2001.

[6] Aula de estimação recursiva (RLS), material da disciplina (Aula 4). [A incluir: referência completa.]
