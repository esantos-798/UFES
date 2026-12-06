# Identificação do Atraso de Enfileiramento e Detecção de Falhas em 5G Network Slicing sobre Nó de Transporte OTN

> **Guia de uso deste documento:** Este texto reorganiza `artigo_rascunho_v0.3_completo.md` alinhando-o ao escopo definido em `PROTOCOLO_FINAL.md`, aos resultados validados no MATLAB/Ident (Lista 2) e às regras formais do template `SBAconf-WORD.docx` (duas colunas, citações no estilo **Harvard** — autor/ano, sem `[1], [2]` — equações numeradas à direita e figuras inseridas como arquivo).
>
> **Atenção aos números entre versões:** Os resultados da Etapa 2 (`dados_calibracao_Ts*.csv`, semente `5000`, e `modelo_protocolo_Ts*.json`, mediana das sementes `5000–5019`) já refletem a reexecução de `02/12/2026`. Nos trechos das Etapas 3–6 (RLS, Kalman, CUSUM e Plano B), os números marcados com `[*]` vêm da rodada de referência documentada em `projeto_scripts/README.md` (`CAL_SEED = 999` / `42`) e devem ser conferidos caso você conclua a reexecução completa das Etapas 3–6 com `modelo_protocolo_Ts*.json`.

---

**Autor:** Eduardo Ribeiro dos Santos*  
*Universidade Federal do Espírito Santo, Vitória, ES, Brasil (Tel: (19) 98396-5666; e-mail: eduardo.santos.50@edu.ufes.br).  
*(Corrigido no `SBAconf-WORD.docx`: removido `CO 80305Brasil` herdado do template do NIST e corrigido espaço antes de `edu.ufes.br`.)*

---

**Abstract:** Queueing delay at shared transport nodes conditions compliance with the 1 ms Service Level Agreement (SLA) for Ultra-Reliable Low-Latency Communication (URLLC) services in 5G networks with disaggregated RAN. However, worst-case network-calculus bounds do not provide a delay model driven by operational measurements. This work identifies, as a black box and without neural networks, the relationship between the average traffic rate (input) and the average queueing delay (output) of an Optical Transport Network (OTN) node in a simulated fluid-queue plant, and applies the resulting model to capacity-degradation detection. Nonparametric identification and linear parametric models (ARX, ARMAX, OE, and BJ) are evaluated in MATLAB's System Identification Toolbox (`ident`), together with Least Squares (LS), Instrumental Variables (IV), Extended Least Squares (ELS), Generalized Least Squares (GLS), Recursive Least Squares (RLS), and a Kalman Filter coupled to a reset CUSUM detector and an augmented-state route-switch estimator. With slow polling ($T_s = 100\,\text{ms}$), the delay behaves mostly as a static gain (static model selected in 90% of 100 realizations), whereas with fast polling ($T_s = 20\,\text{ms}$) first-order dynamics become identifiable ($a_1 \approx -0{,}16$, time constant $\approx 10\,\text{ms}$) and LS exhibits bias relative to IV, ELS, and GLS. Under calibrated process and sensor noise covariances, the Kalman filter achieves $\approx 95{,}6\%$ two-sigma coverage, and the reset CUSUM detector achieves $0{,}84$ false alarms/day with $0\%$ missed detections for $10\%$ capacity drops, while the augmented-state filter distinguishes propagation steps caused by protection switching (APS) from genuine degradations. All results rely on simulated data.

**Resumo:** O atraso de enfileiramento em nós de transporte compartilhados condiciona o cumprimento do *Service Level Agreement* (SLA) de 1 ms dos serviços *Ultra-Reliable Low-Latency Communication* (URLLC) em redes 5G com RAN desagregada. Contudo, os limites de pior caso do cálculo de rede não fornecem um modelo dinâmico do atraso a partir de grandezas medidas em operação. Este trabalho identifica, como caixa-preta e sem redes neurais, a relação entre a taxa média de tráfego (entrada) e o atraso médio de fila (saída) de um nó *Optical Transport Network* (OTN) em uma fila fluida simulada, aplicando o modelo à detecção de perda de capacidade. Combinam-se identificação não paramétrica, comparação de estruturas lineares no *Toolbox Ident* do MATLAB (`ARX`, `ARMAX`, `OE` e `BJ`), análise de polarização entre Mínimos Quadrados (MQ), Variáveis Instrumentais (VI), MQ Estendido (MQE) e MQ Generalizado (MQG), estimação recursiva (MQR/RLS) e Filtro de Kalman acoplado a um detector CUSUM com *reset* e a um estimador de degrau por estado aumentado. Com *polling* lento ($T_s = 100\,\text{ms}$), o atraso comporta-se como ganho estático em 90% de 100 realizações; com *polling* rápido ($T_s = 20\,\text{ms}$), emerge dinâmica de primeira ordem ($a_1 \approx -0{,}16$, constante de tempo de cerca de 10 ms) e o MQ subestima $|a_1|$ em relação a VI, MQE e MQG. Com covariâncias calibradas, o filtro de Kalman alcança cobertura de $95{,}6\%$ na faixa de $\pm 2\sigma$, o detector CUSUM com *reset* atinge $0{,}84$ alarme falso/dia com $0\%$ de falso negativo para quedas de $10\%$ de capacidade, e o filtro de estado aumentado separa trocas de rota (APS) de degradações reais. Os resultados baseiam-se em dados simulados.

**Palavras-chave:** Identificação de Sistemas; ARX; Mínimos Quadrados; Variáveis Instrumentais; Filtro de Kalman; Detecção de Falhas; URLLC; OTN; 5G.

---

## 1. INTRODUÇÃO

*(Ajustes feitos em relação ao que já está no `SBAconf-WORD.docx`: citações convertidas para o formato Harvard `(Autor, Ano)` exigido pelo template SBA, correção de "curva de chamada" para "curva de chegada", "planta fluída" para "planta fluida" e inclusão do Filtro de Kalman / Detecção de Falhas no fechamento da introdução.)*

A comercialização das redes 5G e o início das pesquisas rumo ao 6G mantêm a latência no centro da agenda de telecomunicações. Serviços de comunicação ultraconfiável e de baixa latência (URLLC), como o controle de robôs em automação industrial, exigem atrasos fim a fim da ordem de 1 ms (Rocha et al., 2023). Em redes de acesso por rádio (RAN) desagregadas (RU, DU e CU), esse requisito deve ser cumprido sobre uma rede de transporte compartilhada entre fatias de serviço (*network slicing*), como URLLC e *enhanced Mobile Broadband* (eMBB). Nessa rede, cada nó forma filas, e o atraso de enfileiramento acumulado ao longo do caminho compõe o atraso total. Neste trabalho, o nó de transporte considerado é um nó OTN.

No trabalho de referência, Rocha et al. (2023) formulam um problema de alocação de recursos em que o atraso fim a fim é limitado por cálculo de rede determinístico (Le Boudec e Thiran, 2001), com curva de chegada $\alpha(t) = \rho t + \sigma$ e curva de serviço $\beta(t) = R[t - T]^+$, resultando no limitante de pior caso $d_{\max} = T + \sigma/R$ para um fluxo em um nó. Esse limite entra como restrição na otimização do lucro da operadora, e simulações em OMNeT++ não registram violações do SLA de 1 ms. Outras frentes recentes utilizam aprendizado por reforço profundo para fatiamento com garantia de latência em O-RAN (Raftopoulos et al., 2024) ou otimização de fatiamento para URLLC em redes de campus (Zacarias et al., [ano — verificar]).

Essas abordagens dimensionam ou alocam recursos a partir de parâmetros nominais conhecidos das curvas de chegada e de serviço. Em operação, entretanto, a gerência da rede observa apenas contadores de tráfego e medidas de atraso, sem acesso direto à capacidade efetiva instantânea ou ao estado interno das filas. Surge assim a necessidade de um modelo caixa-preta do atraso em função da carga, de baixo custo computacional (sem redes neurais), obtido diretamente dos dados de operação e utilizável para monitoramento contínuo e detecção precoce de degradações.

Ao construir esse modelo e acoplá-lo a um detector de falhas, emergem três questões centrais: (i) qual período de amostragem (*polling* de gerência) $T_s$ permite enxergar a dinâmica da fila; (ii) se o estimador de Mínimos Quadrados (MQ) padrão sofre polarização quando o resíduo é colorido, exigindo estimadores como Variáveis Instrumentais (VI), MQ Estendido (MQE) ou MQ Generalizado (MQG); e (iii) como utilizar a inovação do Filtro de Kalman para detectar quedas moderadas de capacidade (5% a 10%) sem disparar falsos alarmes durante comutações normais de proteção óptica (*Automatic Protection Switching* — APS).

As hipóteses investigadas são:
- **H1:** com *polling* lento ($T_s = 100\,\text{ms}$), o atraso médio comporta-se como uma função quase estática da taxa média de tráfego.
- **H2:** com *polling* suficientemente rápido ($T_s = 20\,\text{ms}$), a dinâmica da fila torna-se identificável em um modelo ARX de baixa ordem com acoplamento direto ($n_k = 0$).
- **H3:** quando há dinâmica identificável, o MQ é polarizado pelo erro colorido, e estimadores não polarizados (VI, MQE e MQG) corrigem essa polarização.
- **H4:** a inovação normalizada de um Filtro de Kalman calibrado com a variância do resíduo e o ruído do sensor, acumulada via CUSUM com *reset*, detecta degradações de capacidade antes que o atraso viole de forma sustentada o orçamento do nó, enquanto um filtro de estado aumentado permite distinguir degraus determinísticos de troca de rota (APS).

A Seção 2 resume a fundamentação teórica; a Seção 3 descreve a planta fluida simulada, o procedimento no *Toolbox Ident* do MATLAB e os detectores; a Seção 4 apresenta os resultados de identificação, estimadores, MQR, Filtro de Kalman, detecção e verificação em planta de pacotes; e a Seção 5 conclui o trabalho.

---

## 2. FUNDAMENTAÇÃO TEÓRICA

*(No `SBAconf-WORD.docx`, você parou no início da Subseção 2.2. Abaixo está a Seção 2 completa para continuar exatamente dali, usando a notação das aulas e equações numeradas no padrão SBA.)*

### 2.1 Modelo ARX e Estruturas Lineares Paramétricas

Adota-se a convenção do *Toolbox Ident* e das aulas da disciplina (equivalente à forma polinomial discreta descrita em Aguirre, 2007, Seção 2.6):

$$A(q)\,y(t) = B(q)\,u(t - n_k) + e(t) \tag{1}$$

em que $q^{-1}$ é o operador de atraso, $A(q) = 1 + a_1 q^{-1} + \dots + a_{n_a} q^{-n_a}$, $B(q) = b_1 + b_2 q^{-1} + \dots + b_{n_b} q^{-(n_b-1)}$ e $n_k$ é o atraso puro de transporte da entrada. Expandindo (1) na forma de regressão linear nos parâmetros, tem-se:

$$y(t) = \psi^T(t)\theta + e(t) \tag{2}$$

com vetor de regressores $\psi(t) = [-y(t-1)\; \dots\; -y(t-n_a)\; u(t-n_k)\; \dots\; u(t-n_k-n_b+1)]^T$ e vetor de parâmetros $\theta = [a_1\; \dots\; a_{n_a}\; b_1\; \dots\; b_{n_b}]^T$. Nesta convenção, o polo discreto de um modelo de primeira ordem é $z = -a_1$, com constante de tempo equivalente $\tau = -T_s / \ln(|a_1|)$ para $a_1 < 0$. *(Nota de notação: em Aguirre (2007), o somatório autorregressivo é escrito com sinal positivo, $y(t) = a_1^{\text{Ag}} y(t-1) + \dots$, de modo que $a_i = -a_i^{\text{Ag}}$.)*

No *Toolbox Ident* do MATLAB, avalia-se também se estruturas lineares mais gerais (Aguirre, 2007, Seção 2.6) melhoram o ajuste em relação ao ARX: ARMAX, que adiciona um polinômio de média móvel $C(q)e(t)$ ao ruído; *Output-Error* (OE), $y(t) = [B(q)/F(q)]u(t-n_k) + e(t)$; e Box-Jenkins (BJ), $y(t) = [B(q)/F(q)]u(t-n_k) + [C(q)/D(q)]e(t)$.

### 2.2 Mínimos Quadrados, Polarização e Estimadores Consistentes

*(Continuação direta da linha `"O estimador de MQ é"` do `SBAconf-WORD.docx`)*

O estimador de MQ em lote é dado por:

$$\hat{\theta}_{\text{MQ}} = (\Psi^T \Psi)^{-1} \Psi^T Y \tag{3}$$

em que $\Psi$ empilha os vetores $\psi^T(t)$ e $Y$ empilha $y(t)$. Substituindo (2) em (3), obtém-se:

$$\hat{\theta}_{\text{MQ}} = \theta + \left(\frac{1}{N}\Psi^T\Psi\right)^{-1}\left(\frac{1}{N}\sum_{t=1}^{N}\psi(t)\,e(t)\right) \tag{4}$$

A consistência ($\hat{\theta}_{\text{MQ}} \to \theta$) exige que $R_\psi = \frac{1}{N}\Psi^T\Psi$ seja não singular (entrada persistentemente excitante) e que a correlação cruzada $\frac{1}{N}\sum \psi(t)e(t)$ convirja para zero (Aguirre, 2007, Cap. 6). Quando $e(t)$ é colorido (não é ruído branco) e há regressores de saída em $\psi(t)$, o termo $y(t-1)$ correlaciona-se com $e(t)$ e o MQ torna-se **polarizado**, além de a fórmula clássica de covariância $\widehat{\text{Cov}}(\hat{\theta}) = \hat{\sigma}^2 (\Psi^T\Psi)^{-1}$ deixar de ser exata.

Para eliminar a polarização, empregam-se três famílias clássicas (Aguirre, 2007, Cap. 7):
- **Variáveis Instrumentais (VI, Seção 7.5):** substitui-se $\Psi$ por uma matriz de instrumentos $Z$ correlacionada com os regressores úteis e não correlacionada com $e(t)$, $\hat{\theta}_{\text{VI}} = (Z^T \Psi)^{-1} Z^T Y$. Testam-se duas escolhas: VI-1, com saída filtrada auxiliar $z(t) = [-\hat{y}_{\text{MQ}}(t-1),\; u(t)]^T$, e VI-2, puramente baseada em entradas $z(t) = [u(t-1),\; u(t)]^T$.
- **MQ Estendido (MQE / EMQ, Seção 7.2):** incorpora estimativas recursivas dos resíduos $\xi(t-1)$ no vetor de regressores, aproximando um modelo ARMAX por regressão pseudolinear iterativa (adequado quando o ruído segue processo MA).
- **MQ Generalizado (MQG / GMQ, Seções 7.3–7.4):** ajusta iterativamente um filtro autorregressivo descorrelacionador $D(q) = 1 + d_1 q^{-1}$ sobre os resíduos $\xi(t)$, filtra $y^*(t) = D(q)y(t)$ e $u^*(t) = D(q)u(t)$ e reaplica o MQ (adequado quando o ruído segue processo AR).

### 2.3 Mínimos Quadrados Recursivos (MQR / RLS)

Para rastrear alterações de regime em tempo real sem reinverter matrizes, utiliza-se a formulação recursiva com fator de esquecimento $\lambda \in [0{,}90;\, 1{,}00]$ (Aguirre, 2007, Cap. 8, Seções 8.3 e 8.5):

$$K(t) = \frac{P(t-1)\psi(t)}{\lambda + \psi^T(t)P(t-1)\psi(t)} \tag{5}$$

$$\hat{\theta}(t) = \hat{\theta}(t-1) + K(t)\big[y(t) - \psi^T(t)\hat{\theta}(t-1)\big] \tag{6}$$

$$P(t) = \frac{P(t-1) - K(t)\psi^T(t)P(t-1)}{\lambda} + Q_{\text{rw}} \tag{7}$$

em que $P(0) = P_0 I$ e o termo aditivo $Q_{\text{rw}} = q I$ impede a estagnação de $P(t)$ (passeio aleatório dos parâmetros), mantendo a sensibilidade do estimador a variações de capacidade da planta.

### 2.4 Filtro de Kalman Linear, Consistência e Detecção de Falhas

Representando o modelo ARX identificado na forma de espaço de estados (com $\Phi = -a_1$, $H = 1$ e entradas exógenas $u$), o Filtro de Kalman discreto executa em cada amostra a **etapa de propagação** (a priori, sobrescrito `−`) e a **etapa de correção** (a posteriori, sobrescrito `+`) (Aguirre, 2007, Seção 9.3):

$$\hat{x}^-(t) = \Phi \hat{x}^+(t-1) + \sum_{j=0}^{n_b-1} b_{j+1}\, u(t-j) \tag{8}$$

$$P^-(t) = \Phi P^+(t-1)\Phi^T + \Upsilon Q \Upsilon^T \tag{9}$$

$$\nu(t) = y(t) - H\hat{x}^-(t), \qquad S(t) = H P^-(t) H^T + R \tag{10}$$

$$K_f(t) = P^-(t) H^T S(t)^{-1} \tag{11}$$

$$\hat{x}^+(t) = \hat{x}^-(t) + K_f(t)\nu(t), \qquad P^+(t) = \big(I - K_f(t)H\big)P^-(t) \tag{12}$$

em que $\Upsilon = 1$ neste modelo escalar, $\nu(t)$ é a **inovação**, $S(t)$ é sua variância prevista, $Q$ é a covariância do ruído de processo e $R$ é a covariância do ruído de medição. Quando o filtro está consistente, a estatística de inovação normalizada $\text{NIS}(t) = \nu(t)^2 / S(t)$ possui média unitária (para saída escalar) e $\sim 95\%$ dos erros de estimação permanecem dentro de $\pm 2\sqrt{P^+(t)}$.

Para detecção de falhas, utiliza-se o detector **CUSUM unilateral com *reset*** sobre a inovação padronizada $z(t) = \nu(t)/\sqrt{S(t)}$:

$$g(t) = \max\big(0,\; g(t-1) + z(t) - k_{\text{ref}}\big) \tag{13}$$

disparando alarme quando $g(t) \ge h$ e zerando $g(t)$ após o evento. Para separar degradações reais de comutações de rota óptica (APS), formula-se também um filtro de **estado aumentado** $s(t) = [x(t),\; d(t)]^T$, onde $d(t+1) = d(t) + w_d(t)$ (com variância $Q_D$) estima o degrau constante de latência de propagação na saída $y(t) = x(t) + d(t) + v(t)$.

---

## 3. MATERIAIS E MÉTODOS

### 3.1 Planta Fluida Simulada e Protocolo Experimental

O ambiente de simulação modela um nó de transporte OTN como uma fila fluida discreta em passo fino $\Delta t = 1\,\text{ms}$:

$$b[n+1] = \max\big(0,\; b[n] + (u[n] - C[n])\Delta t\big), \qquad d_{\text{fila}}[n] = \frac{b[n]}{C[n]} \tag{14}$$

A taxa de chegada instantânea $u[n]$ combina média de $8{,}2\,\text{Gbps}$ (utilização nominal $\rho \approx 0{,}82$ para capacidade $C = 10\,\text{Gbps}$), componente lenta AR(1) (desvio $0{,}25\,\text{Gbps}$, constante de correlação $2\,\text{s}$) e microrrajadas brancas por milissegundo (desvio $3{,}0\,\text{Gbps}$). A gerência observa apenas as médias por intervalo de *polling* $T_s$ com ruído de medição aditivo ($\sigma_y = 0{,}01\,\text{ms}$ e $\sigma_u = 0{,}02\,\text{Gbps}$). Os parâmetros estão resumidos na Tabela 1.

**Tabela 1.** Parâmetros da planta fluida simulada e do protocolo.

| Parâmetro | Valor |
|---|---|
| Passo interno da fila fluida ($\Delta t$) | $1\,\text{ms}$ |
| Capacidade nominal ($C$) | $10\,\text{Gbps}$ |
| Falhas avaliadas (em degrau) | $9{,}0\,\text{Gbps}$ ($-10\%$) e $9{,}5\,\text{Gbps}$ ($-5\%$) |
| Tráfego médio / utilização nominal ($\rho$) | $8{,}2\,\text{Gbps}$ / $\approx 0{,}82$ |
| Componente lenta / Microrrajadas | AR(1) ($\sigma=0{,}25\,\text{Gbps}, \tau=2\,\text{s}$) / $\sigma=3{,}0\,\text{Gbps}$ |
| Ruído de medição ($\sigma_y$ / $\sigma_u$) | $0{,}01\,\text{ms}$ / $0{,}02\,\text{Gbps}$ |
| Períodos de *polling* principais ($T_s$) | $20\,\text{ms}$ (principal) e $100\,\text{ms}$ (contraste) |
| Janela de calibração / validação | $0\text{–}60\,\text{s}$ / $60\text{–}200\,\text{s}$ |

*[Inserir Figura 1: Diagrama de blocos do arranjo experimental — tráfego $\rightarrow$ nó OTN (caixa-preta) $\rightarrow$ polling $T_s$ $(u, y)$ $\rightarrow$ Identificação / Filtro de Kalman / CUSUM + APS.]*

Para evitar vazamento de ajuste para teste, o protocolo fixa conjuntos disjuntos de realizações (sementes): `5000–5019` para calibração dos modelos ARX (usando a mediana dos 20 ajustes como modelo de referência e a semente `5000` para inspeção no *Ident*); `1000–1199` (200 realizações) para Monte Carlo dos estimadores; `40100–40199` para ajuste de $Q_D$ e da tolerância $\text{TOL}$; `7000–7029` e `20000–20299` ($300\,\text{h}$ simuladas) para taxa de falso alarme em regime saudável; `9000–9029` (e lotes estendidos) para latência e falsos negativos; e `70000–70029` para validação final da regra combinada com APS.

### 3.2 Identificação no MATLAB (*Ident*) e Seleção de Ordem

As séries geradas em Python (`dados_calibracao_Ts20ms.csv` e `Ts100ms.csv`) foram exportadas para objetos `iddata` no MATLAB (`ze` para $0\text{–}60\,\text{s}$ e `zv` para $60\text{–}200\,\text{s}$, com remoção da média da janela de estimação). Seguindo o procedimento da Lista 2 no *Toolbox Ident*, compararam-se as famílias `ARX`, `ARMAX`, `OE` e `BJ` (ordens até 3) pelas métricas de ajuste `FIT` (`compare` e métrica absoluta), `AIC`, `FPE` e análise de resíduos (`resid`).

**Detalhe metodológico crítico no *Ident*:** Como $u(t)$ e $y(t)$ representam médias do mesmo intervalo de *polling* $((t-1)T_s, tT_s]$, há acoplamento instantâneo entre entrada e saída ($n_k = 0$). Como o padrão da interface gráfica do *Ident* para modelos discretos é $n_k = 1$, é indispensável alterar o atraso para $n_k = 0$ na estimação.

Para referência não paramétrica, estimou-se a resposta ao impulso por FIR de 41 defasagens via solução de Wiener-Hopf e a resposta em frequência pelo método de Welch (Aguirre, 2007, Cap. 4). A seleção de ordem automática por critério de informação de Akaike (`AIC`) (Aguirre, 2007, Seção 12.3.1) escolheu `ARX(1,2,0)` para $T_s = 20\,\text{ms}$ e `ARX(1,1,0)` para $T_s = 100\,\text{ms}$, e a validação seguiu a análise de autocorrelação dos resíduos e correlação cruzada com a entrada (Aguirre, 2007, Seção 13.4).

### 3.3 Validação dos Estimadores, MQR, Kalman e Regra Combinada (APS)

Antes de aplicar MQ, VI-1, VI-2, MQE e MQG à planta OTN, todos os estimadores foram validados nos exemplos de referência de Aguirre (2007, Cap. 7, Exemplos 7.2.2, 7.2.5 e 7.5.2, escritos na convenção positiva $y(k) = a y(k-1) + b u(k-1) + e(k)$) com $a = 0{,}7$, $b = 0{,}5$, $N = 500$ e 400 realizações de Monte Carlo sob quatro regimes de erro: branco, MA(1) ($c = 0{,}8$), AR(1) ($\phi = 0{,}8$) e ruído de observação ($\sigma^2 = 0{,}01$).

Na etapa de filtragem e detecção (espelhando o estudo de sintonia de $Q$ e $R$ da disciplina), compararam-se três razões de confiança ($Q, R \in \{0{,}01\hat{\sigma}^2,\, 1{,}00\hat{\sigma}^2\}$) e a calibração física ($Q = \hat{\sigma}^2$ do resíduo ARX e $R = \sigma_y^2 = 10^{-4}\,\text{ms}^2$). O detector CUSUM com *reset* opera com $k_{\text{ref}} = 0{,}5$ e limiar $h = 220$ (orçamento temporal máximo $T_{\max} = 15\,\text{s}$). No Plano B, diante de um evento APS reportado no instante $T_E$, aguarda-se $30\,\text{s}$, estima-se o degrau $\hat{d}$ pelo filtro de estado aumentado ($Q_D = 10^{-7}$, taxa de fibra SMF de $4{,}9\,\mu\text{s/km}$) e compara-se $|\hat{d} - \Delta_{\text{esp}}| \le \text{TOL}$ ($\text{TOL} = 14\,\mu\text{s}$): se dentro da tolerância, confirma-se troca de rota; caso contrário, dispara-se alarme de degradação.

---

## 4. RESULTADOS E DISCUSSÃO

### 4.1 Validação dos Estimadores em Sistemas Conhecidos

A Tabela 2 apresenta o viés médio obtido nas 400 realizações do teste de referência. Como esperado pela teoria, sob erro MA(1) o MQ apresenta viés de $+0{,}044$ (limite teórico $+0{,}045$), enquanto VI-1, VI-2 e MQE reduzem o viés a $-0{,}002$. Sob erro AR(1), apenas VI-2 e MQG eliminam a polarização ($-0{,}003$ e $-0{,}007$), confirmando que a implementação reproduz o comportamento teórico esperado.

**Tabela 2.** Viés médio de $\hat{a}$ em modelos de referência ($a = 0{,}7$, $N = 500$, 400 realizações).

| Cenário de erro | MQ | VI-1 | VI-2 | MQE | MQG |
|---|---|---|---|---|---|
| Erro branco | $0{,}000$ | $0{,}000$ | $0{,}000$ | $0{,}000$ | $0{,}000$ |
| Erro MA(1), $c = 0{,}8$ | $+0{,}044$ | $-0{,}002$ | $-0{,}002$ | $-0{,}002$ | $-0{,}018$ |
| Erro AR(1), $0{,}8$ | $+0{,}159$ | $+0{,}116$ | $-0{,}003$ | $+0{,}130$ | $-0{,}007$ |
| Ruído de observação ($\sigma^2=0{,}01$) | $-0{,}014$ | $0{,}000$ | $0{,}000$ | $0{,}000$ | $-0{,}004$ |

*[Inserir Figura 2: `grafico_validacao_aguirre.png`]*

### 4.2 Identificação Não Paramétrica e Comparação de Estruturas no *Ident* ($T_s = 20\,\text{ms}$ vs. $100\,\text{ms}$)

A Tabela 3 resume os resultados obtidos diretamente no MATLAB (*Toolbox Ident*) sobre a realização de referência (`semente 5000`, $0\text{–}60\,\text{s}$ para estimação e $60\text{–}200\,\text{s}$ para validação). Destacam-se três achados:
1. O ajuste com $n_k = 1$ (padrão do *Ident*) colapsa para $\text{FIT} \approx 1\text{–}2\%$, confirmando a necessidade de $n_k = 0$.
2. Em $T_s = 20\,\text{ms}$, `ARX(1,2,0)` atinge $\text{FIT}_{\text{sim}} = 22{,}79\%$ ($\text{FIT}_{\text{1-passo}} = 23{,}14\%$) com $A(q) = 1 - 0{,}0625q^{-1}$ e $B(q) = 0{,}1006 + 0{,}0090q^{-1}$. Estruturas mais complexas (`ARMAX`, `OE`, `BJ`) empatam em $\text{FIT}_{\text{sim}} \approx 22{,}80\%$ e $\text{AIC} \approx -4{,}93$, evidenciando que a variância residual decorre das não linearidades da fila sob rajadas de $1\,\text{ms}$ e que não há ganho em abandonar a parcimônia do ARX.
3. Em $T_s = 100\,\text{ms}$, o modelo `ARX(1,1,0)` obtém o maior ajuste ($\text{FIT}_{\text{sim}} = 29{,}86\%$), com polo próximo de zero ($a_1 = +0{,}0362$, $b_1 = 0{,}1199$), confirmando **H1** (comportamento essencialmente estático $y \approx 0{,}12\,u$). Na mediana das 20 calibrações (`modelo_protocolo`), obtêm-se $\theta = [-0{,}1030;\; 0{,}1065;\; 0{,}0063]$ em $20\,\text{ms}$ ($\hat{\sigma}^2 = 8{,}61\cdot 10^{-3}\,\text{ms}^2$) e $\theta = [-0{,}0338;\; 0{,}1192]$ em $100\,\text{ms}$ ($\hat{\sigma}^2 = 2{,}11\cdot 10^{-3}\,\text{ms}^2$).

**Tabela 3.** Comparação de estruturas paramétricas na validação ($60\text{–}200\,\text{s}$, semente `5000`, MATLAB).

| Modelo | $T_s = 20\,\text{ms}$ ($\text{FIT}_{\text{sim}}$ / $\text{AIC}$) | $T_s = 100\,\text{ms}$ ($\text{FIT}_{\text{sim}}$ / $\text{AIC}$) |
|---|---|---|
| `ARX(1,1,1)` ($n_k=1$) | $0{,}98\%$ / $-4{,}41$ | $1{,}84\%$ / $-5{,}71$ |
| `ARX(1,1,0)` | $22{,}59\%$ / $-4{,}93$ | **$29{,}86\%$ / $-6{,}33$** |
| `ARX(1,2,0)` | **$22{,}79\%$ / $-4{,}93$** | $29{,}13\%$ / $-6{,}34$ |
| `ARMAX(1,2,1,0)` | $22{,}80\%$ / $-4{,}93$ | $28{,}91\%$ / $-6{,}34$ |
| `OE(1,1,0)` | $22{,}80\%$ / $-4{,}93$ | $29{,}32\%$ / $-6{,}34$ |
| `BJ(1,1,1,1,0)` | $22{,}80\%$ / $-4{,}93$ | $29{,}37\%$ / $-6{,}34$ |

Na varredura de $T_s$ de $10$ a $500\,\text{ms}$ (40 realizações por ponto), o AIC seleciona modelo dinâmico em $100\%$ das realizações para $T_s \le 20\,\text{ms}$ (constante de tempo $\approx 7\text{–}10\,\text{ms}$), contra apenas $12{,}5\%$ em $100\,\text{ms}$ ($90\%$ estático em 100 realizações) e $0\%$ em $500\,\text{ms}$, corroborando **H2**. Esse comportamento ilustra o compromisso clássico na escolha do período de amostragem discutido por Aguirre (2007, Seção 12.2.3): a subamostragem ($T_s \ge 100\,\text{ms}$) apaga a memória dinâmica da fila e reduz a relação entrada-saída a um ganho estático, enquanto a redução de $T_s$ para $20\,\text{ms}$ recupera a constante de tempo física sem exigir redundância excessiva, embora imponha telemetria de alta taxa à gerência.

*[Inserir Figura 3: `grafico_nao_parametrico_Ts100ms.png` / `Ts20ms.png` e `matlab/fig_passo1_residuos_Ts20ms.png`.]*  
*[Inserir Figura 4: `grafico_varredura_Ts.png`.]*

### 4.3 Polarização do MQ e Incerteza via Monte Carlo

Nas 200 realizações independentes (Tabela 4), com $T_s = 100\,\text{ms}$ todos os estimadores coincidem em $a_1 \approx -0{,}03$. Já em $T_s = 20\,\text{ms}$, a média do MQ é $a_1 = -0{,}1324 \pm 0{,}0299$, enquanto VI-1 ($-0{,}1593$), VI-2 ($-0{,}1644$), MQE ($-0{,}1590$) e MQG ($-0{,}1542$) deslocam-se consistentemente em $\approx 0{,}025$ (cerca de $17\%$ de $|a_1|$) e concordam entre si, confirmando **H3**. Na janela de calibração de $60\,\text{s}$ da semente `5000` (Passo 2 em MATLAB), observa-se o mesmo padrão: MQ dá $-0{,}0986$, contra $-0{,}1493$ a $-0{,}1514$ nos demais ($\approx 3{,}7$ erros-padrão do MQ).

Adicionalmente, a fórmula assintótica $\hat{\sigma}^2(\Psi^T\Psi)^{-1}$ subestima o desvio empírico do Monte Carlo (razão de $\approx 2{,}8\times$ para $a_1$ em $T_s = 20\,\text{ms}$), pois o resíduo da fila exibe variância dependente da carga e caudas pesadas, justificando o reporte de incerteza via Monte Carlo.

**Tabela 4.** Média $\pm$ desvio-padrão de $\hat{a}_1$ em 200 realizações de Monte Carlo.

| Estimador | $T_s = 100\,\text{ms}$ | $T_s = 20\,\text{ms}$ |
|---|---|---|
| MQ | $-0{,}030 \pm 0{,}030$ | $-0{,}132 \pm 0{,}030$ |
| VI-1 | $-0{,}032 \pm 0{,}041$ | $-0{,}159 \pm 0{,}026$ |
| VI-2 | $-0{,}031 \pm 0{,}040$ | $-0{,}164 \pm 0{,}027$ |
| MQE | $-0{,}032 \pm 0{,}041$ | $-0{,}159 \pm 0{,}026$ |
| MQG (GMQ) | $-0{,}032 \pm 0{,}040$ | $-0{,}154 \pm 0{,}026$ |

*[Inserir Figura 5: `matlab/fig_passo2_histogramas_mc_Ts20ms.png` (e/ou `grafico_estimadores_Ts20ms.png`).]*

### 4.4 Estimação Recursiva (MQR / RLS)

Na série com falha de capacidade em $t = 150\,\text{s}$ ($10 \rightarrow 9\,\text{Gbps}$), o MQR com $\lambda = 0{,}98$ rastreia o regime nominal e responde à mudança estrutural da fila: em $T_s = 100\,\text{ms}$ `[*]`, $a_1$ desloca-se de $-0{,}041$ (saudável) para $-0{,}472$ (pós-falha) e $b_1$ de $0{,}107$ para $0{,}786$; em $T_s = 20\,\text{ms}$ `[*]`, $a_1$ vai de $-0{,}104$ para $-0{,}563$. Valores menores de $\lambda$ aumentam a rapidez de rastreamento às custas de maior variância (desvio de $a_1$ em $100\,\text{ms}$ cai de $0{,}135$ com $\lambda=0{,}95$ para $0{,}078$ com $0{,}98$ e $0{,}047$ com $0{,}99$ `[*]`), enquanto a inicialização $P_0 = 10^4 I$ com passeio aleatório $q = 10^{-6}$ evita divergência numérica.

*[Inserir Figura 6: `matlab/fig_passo3_mqr_Ts20ms.png` (ou `grafico_rls_Ts20ms.png`).]*

### 4.5 Filtro de Kalman e Testes de Consistência

Reproduzindo em $T_s = 20\,\text{ms}$ os três cenários didáticos de sintonia de $Q$ e $R$ no MATLAB (Tabela 5), verifica-se que confiar apenas no modelo ($R$ alto) reduz o ganho para $K_f = 0{,}010$ e degrada o acompanhamento ($\text{RMSE} = 0{,}100\,\text{ms}$, cobertura de $22{,}0\%$), enquanto a calibração física ($Q = \hat{\sigma}^2$, $R = (0{,}01\,\text{ms})^2$) obtém $K_f = 0{,}986$, $\text{RMSE} = 0{,}0098\,\text{ms}$ e cobertura de **$95{,}6\%$** dentro de $\pm 2\sigma$ (consistente com os $95{,}8\%$ da rodada de referência em Python `[*]`). A autocorrelação lag-1 da inovação permanece negativa ($-0{,}27$ em $20\,\text{ms}$ `[*]`), sinalizando que o erro de modelagem possui estrutura não branca, já capturada na calibragem empírica de limiar do CUSUM.

**Tabela 5.** Comparação de sintonia de $Q$ e $R$ no Filtro de Kalman ($T_s = 20\,\text{ms}$, MATLAB).

| Caso ($Q,\, R$) | Interpretação | $\text{RMSE}$ saudável ($\text{ms}$) | Ganho $K_f$ | Cobertura $\pm 2\sigma$ |
|---|---|---|---|---|
| $Q = 0{,}01\hat{\sigma}^2,\; R = 0{,}01\hat{\sigma}^2$ | Confia igualmente em ambos | $0{,}0503$ | $0{,}500$ | $30{,}0\%$ |
| $Q = 0{,}01\hat{\sigma}^2,\; R = 1{,}00\hat{\sigma}^2$ | Confia no modelo | $0{,}0998$ | $0{,}010$ | $22{,}0\%$ |
| $Q = 1{,}00\hat{\sigma}^2,\; R = 0{,}01\hat{\sigma}^2$ | Confia na medida | $0{,}0098$ | $0{,}990$ | $91{,}3\%$ |
| $Q = \hat{\sigma}^2,\; R = (0{,}01\,\text{ms})^2$ | **Calibrado (físico)** | **$0{,}0098$** | **$0{,}986$** | **$95{,}6\%$** |

*[Inserir Figura 7: `matlab/fig_passo4_kalman_deteccao_cusum.png` e `fig_passo4_kalman_caso_2.png` / `4.png`.]*

### 4.6 Detecção de Falhas (CUSUM com Reset) e Troca de Rota (APS)

Avaliando o Plano A em regime saudável prolongado (`199 horas` simuladas `[*]`), o detector CUSUM com *reset* ($k_{\text{ref}} = 0{,}5$, $h = 220$) produz **$0{,}84$ alarme falso por dia** (IC $95\%$: $0{,}34$ a $1{,}74$). Nos testes de falha com $T_{\max} = 15\,\text{s}$ `[*]`, alcança **$0\%$ de falsos negativos** ($0/200$) para quedas de $10\%$ de capacidade (latência mediana de $1{,}3\,\text{s}$) e **$2{,}5\%$** ($5/200$) para quedas sutis de $5\%$ (latência mediana de $7{,}2\,\text{s}$, $p_{90} = 12\,\text{s}$), superando amplamente o teste instantâneo de $\text{NIS}$ e regras simples de persistência.

No Plano B (eventos APS em $T_E = 100\,\text{s}$), o filtro de estado aumentado com $Q_D = 10^{-7}$ estima degraus de $10\,\mu\text{s}$ e $100\,\mu\text{s}$ em $+30\,\text{s}$ com erro mediano de $\approx 2{,}7\text{–}3{,}0\,\mu\text{s}$ e desvio de $5\text{–}7\,\mu\text{s}$ `[*]`. Nas 30 sementes independentes de validação final (`70000–70029` `[*]`), a regra combinada com $\text{TOL} = 14\,\mu\text{s}$ obteve **$0\%$ de falso alarme** nas 60 trocas puras de rota, enquanto detectou **$100\%$** das degradações de $10\%$ e **$96{,}7\%$** das de $5\%$ mesmo quando sobrepostas a uma troca de rota, confirmando **H4**.

### 4.7 Verificação na Planta de Pacotes (OMNeT++) e Limitações

Como verificação externa de ordem de grandeza, analisou-se a rede de pacotes do artigo de referência (OMNeT++ 6.0.3 / INET 4.4.2, escalonador WRR com 8 filas e 5 réplicas de $10\,\text{s}$ por taxa). Nessa planta, o $p_{99}$ do atraso de fila URLLC é de $230\,\mu\text{s}$ ($\text{SR4} = 1{,}1\,\text{Gbps}$) e $127\,\mu\text{s}$ ($1{,}2\,\text{Gbps}$), e o atraso médio por intervalo de *polling* exibe memória fraca apenas em $T_s = 1\text{–}2\,\text{ms}$ ($a_1 \approx -0{,}10$ a $-0{,}15$, autocorrelação lag-1 de $+0{,}12$ a $+0{,}15$), tornando-se praticamente branco para $T_s \ge 5\,\text{ms}$.

Isso evidencia uma limitação importante: a escala de $T_s$ necessária para identificar dinâmica depende da planta (a fila fluida abstrai o escalonamento WRR por pacote e fontes eMBB periódicas). Além disso, todos os dados são sintéticos com ruídos gaussianos conhecidos por construção, carga média estacionária sem validação em tráfego real de operadora e eventos APS modelados como degraus ideais conhecidos.

---

## 5. CONCLUSÕES

Este trabalho mostrou que a identificação caixa-preta por modelos lineares de baixa ordem, sem redes neurais, captura a relação carga-atraso de um nó OTN e viabiliza detecção rápida de degradações de capacidade quando integrada ao Filtro de Kalman e ao CUSUM com *reset*. O período de amostragem atua como parâmetro de projeto decisivo: $T_s = 100\,\text{ms}$ reduz a planta fluida a um ganho estático ($90\%$ das realizações), enquanto $T_s = 20\,\text{ms}$ revela dinâmica de primeira ordem identificável (`ARX(1,2,0)` no *Ident* com $n_k = 0$), expondo uma polarização de $\approx 0{,}025$ no MQ corrigida por VI, MQE e MQG e exigindo Monte Carlo para quantificar a incerteza paramétrica. Na etapa de monitoramento, a calibração física de $Q$ e $R$ garante consistência estatística (cobertura $\approx 95{,}6\%$) e permite detectar quedas de $10\%$ de capacidade em $1{,}3\,\text{s}$ com menos de 1 alarme falso por dia, ao passo que a estimação de degrau por estado aumentado isola comutações normais de rota (APS). Como trabalhos futuros, destacam-se a revalidação em séries reais de telemetria em *streaming*, a excitação variável em simuladores de pacotes e a integração direta aos limites de cálculo de rede.

---

## REFERÊNCIAS *(Estilo Harvard exigido pelo template SBA)*

Aguirre, L. A. (2007). *Introdução à Identificação de Sistemas: Técnicas Lineares e Não-Lineares Aplicadas a Sistemas Reais*. 3ª edição revista e ampliada. Editora UFMG, Belo Horizonte.

Le Boudec, J.-Y. and Thiran, P. (2001). *Network Calculus: A Theory of Deterministic Queuing Systems for the Internet*. Springer, Berlin.

Raftopoulos, R., D'Oro, S., Melodia, T., and Schembra, G. (2024). DRL-based Latency-Aware Network Slicing in O-RAN with Time-Varying SLAs. In *2024 International Conference on Computing, Networking and Communications (ICNC)*, pp. 737–743. IEEE.

Rocha, F. G. C., Almeida, G. M. F., Cardoso, K. V., Both, C. B., and Rezende, J. F. (2023). Optimal Resource Allocation with Delay Guarantees for Network Slicing in Disaggregated RAN. *arXiv preprint arXiv:2305.17321v2*.

Zacarias, I., Carpio, F., Drummond, A. C., and Jukan, A. ([ano — verificar]). Optimum Network Slicing for Ultra-Reliable Low Latency Communication (URLLC) Services in Campus Networks. [Veículo/arXiv — verificar].
