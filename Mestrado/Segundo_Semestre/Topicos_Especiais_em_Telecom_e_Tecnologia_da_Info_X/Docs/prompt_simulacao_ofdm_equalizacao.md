# Prompt: enlace OFDM com canal filtrante, símbolos de treinamento e equalização

> Gerado a partir das anotações manuscritas `Docs/1.jpeg` (figura 1) e `Docs/2.jpeg` (figura 2).
> Estilo análogo a `Docs/prompt_codigo_5g_uwoc.md`.

---

## Prompt

Atue como **Desenvolvedor Senior em camada física e instrutor de laboratório de telecomunicações**. O objetivo é evoluir a simulação OFDM já existente neste repositório de um canal puramente AWGN para um enlace OFDM sobre um **canal filtrante com resposta em frequência medida/levantada por varredura**, com **equalização no receptor baseada em símbolos de treinamento conhecidos**.

Trabalhe em MATLAB/GNU Octave e siga rigorosamente o roteiro abaixo, nesta ordem.

### Contexto: o que as figuras descrevem

**Figura 1 — "1º Caso: levantar a resposta em frequência do sistema".** Bancada: PC → DAC → gerador de funções arbitrário (AFG) no Tx → analisador de rede medindo **S21** → ADC / osciloscópio no Rx → RF Amp, com conversão analógico-digital. O gráfico de `|H(f)|` (eixo `f` em MHz, nível de referência ligado a `Vdd`) é **praticamente constante** na banda de interesse, o que justifica dizer que o sistema tem **largura de banda larga** (marcação em ~50). Abaixo, a observação de que um sinal de frequência muito baixa **não é recuperado** pelo sistema (comportamento passa-alta / bloqueio de DC), e que por isso se aplica a **transformada de Fourier** e uma **varredura de frequência** com sinal de grande amplitude para obter o perfil do canal. Nota final: o mesmo procedimento se repete com o **sistema VLC (modulação pelo brilho)**.

**Figura 2 — Consequência: equalização.** "Com esse sistema, é esperado um ruído muito grande (> 6 dB), e neste caso depende muito de uma equalização." O espectro do **sinal OFDM** (banda ~50 MHz) **convolui** com a resposta do canal, e a convolução no tempo equivale à multiplicação por `H(f)` — daí o **filtro equalizador**. Usam-se **símbolos de treinamento conhecidos (3 a 4 símbolos)**: transmite-se, aplica-se **FFT** no receptor, obtém-se a **resposta/atenuação do canal** e compara-se com os símbolos de dados desconhecidos (os demais símbolos do quadro não são conhecidos; apenas os de treinamento repetem). A cadeia completa desenhada é: **QAM → IDFT (frequência → tempo) → canal → DFT/FFT (tempo → frequência) → equalização → decisão QAM**.

### 1. Módulo de levantamento da resposta em frequência do sistema (`H(f)`)

- Implementar uma rotina de **varredura de frequência** (equivalente funcional do S21 da bancada da figura 1): excitar o sistema com um conjunto de tons senoidais cobrindo a banda de interesse, do limite inferior (onde o sistema **não** recupera o sinal, efeito passa-alta/bloqueio de DC) até o limite superior da banda plana, e registrar amplitude e fase da saída em relação à entrada.
- Produzir `H(f)` a partir da varredura e **validar a hipótese da figura 1**: plotar `|H(f)|` em dB e `arg H(f)` e verificar/quantificar a faixa em que a resposta é "quase constante" (definir critério objetivo, ex.: ondulação ≤ ±X dB).
- Expor o modelo como **função de transferência reutilizável** (vetor de complexos por bin de FFT), de modo que o mesmo módulo sirva para o canal da bancada e, mais adiante, para o canal **VLC** (o LED modula o brilho e tem `H(f)` próprio, com corte em baixa e largura de banda limitada).
- Não hardcodar `H(f)` "bonito": a resposta deve nascer da varredura simulada do filtro/canal.

### 2. Módulo de transmissão OFDM sobre canal filtrante

- Reaproveitar a geração OFDM já existente em `Simulacao_OFDM_Basica.m` (numerologia 5G NR, SCS = 15 kHz, grade de subportadoras, prefixo cíclico) e a base de `functions_custom/` (`custom_nrOFDMModulate`, `custom_nrSymbolModulate`, etc.), mantendo as duas rotas (com e sem 5G Toolbox).
- Aplicar o canal por **convolução no domínio do tempo** com a resposta ao impulso correspondente a `H(f)`, e **demonstrar numericamente** a equivalência com a multiplicação `Y(f) = X(f)·H(f)` por subportadora (figura 2).
- Inserir ruído com SNR controlada na faixa indicada pela figura 2 (ruído alto, em torno e acima de ~6 dB), de forma que a equalização seja **necessária** e não decorativa.

### 3. Módulo de estrutura de quadro com símbolos de treinamento

- Definir uma estrutura de quadro com **3 a 4 símbolos OFDM de treinamento conhecidos** pelo receptor no início (e/ou periodicamente, como piloto), seguidos dos **símbolos de dados desconhecidos** — exatamente a distinção feita na figura 2.
- Documentar quantos símbolos de treinamento são necessários para que a estimativa de canal fique estável ao longo do quadro e o custo espectral (overhead) que isso introduz.
- Os símbolos de treinamento devem ser **conhecidos apenas pelo transmissor e receptor** (sequência determinística, ex.: sequência pseudoaleatória com semente fixa, ou o próprio padrão piloto 5G NR já implementado em `custom_nrChannelEstimate.m`), **nunca** usados como referência para "resolver" a equalização.

### 4. Módulo de recepção, estimativa de canal e equalização

- Receptor na ordem da figura 2: remover CP → **DFT/FFT** → estimar `Ĥ(f)` nos bins a partir dos símbolos de treinamento → **equalizar por subportadora** → decisão **QAM**.
- Implementar e comparar pelo menos: (a) **sem equalização**, (b) **ZF** (`X̂ = Y/Ĥ`), (c) **MMSE** (`X̂ = Y·conj(Ĥ)/(|Ĥ|² + N0/S)`), mostrando que ZF amplifica ruído nos bins onde `|H(f)|` é pequeno — que é justamente o problema apontado na figura 2.
- **Corrigir a trapaça do código atual**: em `Simulacao_OFDM_Basica.m` a equalização usa `H_mean = mean(rx_syms ./ tx_syms)`, ou seja, depende dos símbolos transmitidos conhecidos. Substituir pela estimativa obtida **somente dos símbolos de treinamento**, mantendo a versão antiga disponível atrás de um parâmetro/desligada por padrão, para servir de linha de base de comparação.
- Interpolar/extrapolar `Ĥ(f)` dos bins de treinamento para os bins de dados e avaliar o efeito disso no desempenho.

### 5. Módulo de métricas, validação e figuras

- Gerar, **com e sem equalização** e para ZF/MMSE: **BER × SNR**, **EVM RMS**, constelação (com e sem rotação residual de fase) e `|H(f)|` vs `Ĥ(f)` sobrepostos.
- Registrar o **overhead** em símbolos de treinamento e a **complexidade** (tempo de processamento) de cada equalizador.
- Validar coerência com a teoria: para canal plano + AWGN, o equalizador MMSE deve convergir ao desempenho já conhecido; para canal filtrante, a equalização deve recuperar o ganho perdido.

### Restrições de implementação (obrigatórias)

- **Código híbrido**: deve rodar em GNU Octave (CI) e em MATLAB com 5G Toolbox, sem depender de toolboxes proprietárias no caminho Octave (mesmo padrão de detecção de ambiente de `Simulacao_OFDM_Basica.m`).
- **Reusar antes de criar**: ancorar em `Simulacao_OFDM_Basica.m`, `functions_custom/` e `old/`; **feature nova entra desligada por padrão**, sem alterar o comportamento das simulações atuais.
- **Atenção ao `cwd`**: existem cópias divergentes de `custom_nrOFDM*` na raiz e em `functions_custom/`. Declarar explicitamente qual caminho está sendo usado e preservar o guard de `SombraPath` da suíte.
- **Figuras**: fundo branco (não o azul do `jet`), sem duplicar EVM no título, auto-scale por painel; ao gravar figuras dos sweeps usar `print` com `-W`, e **não** usar `-W` ao gravar via `getframe` dos mains (os dois caminhos são excludentes).
- Entregas pequenas, commitáveis, com a suíte de testes do repositório passando ao final de cada módulo.

### Critérios de aceite

1. `|H(f)|` obtido por varredura, com a banda "quase constante" quantificada, reproduzindo a afirmação da figura 1.
2. Demonstração numérica de que convolução no tempo = multiplicação por `H(f)` na frequência.
3. Equalização que usa **apenas símbolos de treinamento** e que supera claramente o caso sem equalização em BER/EVM na faixa de ruído alto da figura 2.
4. Comparação ZF × MMSE × sem equalização com explicação do porquê da diferença nos bins de baixo `|H(f)|`.
5. Tudo rodando em Octave no CI e reproduzível a partir de um único script principal.

---

## Incerteza de transcrição (confirmar antes de implementar)

A caligrafia é de caderno e alguns itens ficaram ambíguos. Vale confirmar:

- **Unidades do eixo `f`** — **RESOLVIDO (2026-11-03)**, relendo `Docs/1.jpeg` e `Docs/2.jpeg` ampliados: a única unidade escrita de forma inequívoca em todo o caderno é o **50 MHz** do espectro OFDM da figura 2. Na figura 1 o *tick* é `50 (` com a unidade **rabiscada por cima**, e o rótulo do eixo é literalmente `f (unidade)` — o autor nunca fixou a unidade ali. A prosa que se leu "até 50 Hz" é lapso de anotação: 50 Hz seria banda de áudio, incompatível com AFG + osciloscópio medindo S21 de um *front-end* VLC. **Grafar MHz**, mas tratando os 50 MHz como **faixa investigada / limite do instrumento**, e não como banda útil do enlace — ver §7 de `Novo_Projeto/docs/etapa1_caracterizacao_resposta_em_frequencia.md`: a banca elétrica mede ~50,4 MHz, porém a banda cai ~10,9× (para ~5,2 MHz) quando o LED entra no laço, e a numeração OFDM de referência (`Bw = 10 MHz`, `Fs ≈ 40 MS/s`, Nyquist 20 MHz) não comporta um sinal de 50 MHz.
- **"Se for retirado de rede, gera uma sinalete de frequência baixa"** — a leitura do fenômeno (bloqueio de DC / passa-alta do acoplamento) é provável, mas a frase exata não ficou clara.
- **Contagem de símbolos**: "3 e 4 símbolos conhecidos" e "os outros 9 a 8 símbolos que ele não conhece, só 4 repetem" — os números exatos do quadro (total de símbolos, quantos repetem) não ficaram legíveis. Tratar como parâmetro configurável.
- **"> 6 dB"**: confirmar se é limiar de SNR mínima aceitável sem equalização ou se é figura de mérito do ruído do sistema.
- **Figura 1, "1º Caso"**: sugere que existe um 2º caso em outra página; se houver, incluir.
