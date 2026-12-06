# Roteiro MATLAB / Toolbox `ident` — Projeto 5G/OTN (espelhado na Lista 2)

Esta pasta contém os dados exportados da planta fluida (gerados em Python, sem reimplementar a fila no MATLAB) e os scripts MATLAB equivalentes aos procedimentos da **Lista 2**, para facilitar a inspeção no **`ident`** e a discussão com os professores.

---

## 1. Arquivos gerados

| Arquivo | O que é | Equivale na Lista 2 |
|---|---|---|
| `passo0_exportar_para_ident.m` | Lê `dados_calibracao_Ts*.csv` e `dados_simulacao_Ts*.csv` e gera os `.mat` | Preparação dos dados (`dados` / `ze` / `zv`) |
| `dados_ident_Ts20ms.mat` | Dados prontos para o `ident` com **$T_s = 20\,\text{ms}$** | Entrada para a GUI `ident` |
| `dados_ident_Ts100ms.mat` | Dados prontos para o `ident` com **$T_s = 100\,\text{ms}$** | Entrada para a GUI `ident` |
| `dados_ident_5g_otn.mat` | Todos os cenários consolidados para os Passos 1 a 4 | Workspace completo |
| `passo1_ident_comparacao_modelos.m` | Compara ARX, ARMAX, OE e BJ (ordens $\le 3$), FIT, AIC, FPE, `resid` e `polydata` | **Questão 1** (`ident` + tabela FIT + `th2poly`) |
| `passo2_polarizacao_mq_gmq_vi.m` | MQ, VI-1, VI-2, MQE, GMQ iterativo (`gmq_iterativo.m`), ACF/PACF e histogramas MC | **Questão 2** (polarização + GMQ + Monte Carlo) |
| `passo3_mqr_recursivo.m` | `MQRpadrao` e `MQRinstrumental` com $\lambda \in [0{,}90;\,1{,}00]$ na falha em $t = 150\,\text{s}$ | **Questão 3** (MQR com fator de esquecimento) |
| `passo4_kalman_3_casos.m` | Filtro de Kalman nos 3 casos de $Q$ e $R$ do `motorlinear.m` + caso calibrado + CUSUM | **Questão 6.1** (`motorlinear.m` + detecção) |

Também foi corrigido o script [importar_planta_ident.m](../importar_planta_ident.m) na raiz (que antes misturava `Ts = 0.02` com o CSV de `100 ms`).

---

## 2. Como definir os modelos manualmente no `ident` (passo a passo)

Seguindo exatamente o roteiro de `Interface-grafica-ident.pdf`:

1. Abra o MATLAB na pasta `Projeto_5G_OTN\matlab\` e carregue o cenário desejado:
   ```matlab
   load('dados_ident_Ts20ms.mat')   % ou load('dados_ident_Ts100ms.mat')
   ident
   ```
2. Na janela do **System Identification Tool**:
   - Clique em **Import data** $\rightarrow$ **Data object** e importe `ze` (janela de estimação $0\text{–}60\,\text{s}$, já sem média) e `zv` (janela de validação $60\text{–}200\,\text{s}$, centrada na mesma média).
   - *(Opcional, igual à Figura 2 da apostila)*: se preferir importar os vetores brutos, escolha **Time-domain signals**, preencha Input: `u`, Output: `y`, Starting time: `Ts`, Sampling interval: `Ts` (`0.02` ou `0.1`), e depois use **Preprocess $\rightarrow$ Remove means** e **Select range**.
3. Arraste `ze` para **Working Data** e `zv` para **Validation Data**.
4. Clique em **Estimate $\rightarrow$ Linear Parametric Models**:
   - Escolha a estrutura (`ARX`, `ARMAX`, `OE` ou `BJ`).
   - **PONTO CRÍTICO:** em **Delays (`nk`)**, mude o padrão `1` para **`0`**! Como `u(t)` e `y(t)` são médias do mesmo intervalo de *polling*, existe efeito direto no mesmo passo (`nk = 0`). Com `nk = 1`, o FIT cai de `~23–30%` para `~1–2%`.
   - Teste ordens baixas:
     - Em **$T_s = 20\,\text{ms}$**: `ARX [1 1 0]`, `ARX [1 2 0]` (referência do protocolo), `ARMAX [1 2 1 0]`, `OE [1 1 0]`, `BJ [1 1 1 1 0]`.
     - Em **$T_s = 100\,\text{ms}$**: `ARX [1 1 0]` (referência do protocolo), `ARX [1 2 0]`, `ARMAX [1 1 1 0]`, `OE [1 1 0]`, `BJ [1 1 1 1 0]`.
5. Marque **Model output** e **Model resids** para comparar o **Best Fits** na validação e os correlogramas dos resíduos.
6. Arraste o modelo escolhido para **To Workspace** (ex.: `arx120`) e extraia os polinômios com `polydata(arx120)` (equivalente moderno de `th2poly`).

---

## 3. Resumo dos resultados obtidos no MATLAB (semente 5000)

- **$T_s = 20\,\text{ms}$**:
  - `ARX(1,1,1)` (`nk=1`): `FIT_sim = 0.98%` (perde o acoplamento instantâneo da fila).
  - `ARX(1,2,0)`: `FIT_sim = 22.79%`, `FIT_1step = 23.14%`, `A = [1 -0.0625]`, `B = [0.1006  0.0090]`.
  - `ARMAX(1,2,1,0)`, `OE(1,1,0)` e `BJ(1,1,1,1,0)` ficam todos em `FIT_sim ≈ 22.80%`, mostrando que polinômios mais complexos não superam o `ARX(1,2,0)` parcimonioso.
  - Nos estimadores de Passo 2 (`0–60 s`): `MQ` dá $a_1 = -0{,}0986$, enquanto `VI-1`, `VI-2`, `MQE` e `GMQ` convergem todos entre $-0{,}1493$ e $-0{,}1514$ (diferença de $\approx 3{,}7$ erros-padrão do MQ).
- **$T_s = 100\,\text{ms}$**:
  - `ARX(1,1,0)` obtém o maior `FIT_sim = 29.86%`, com $A = [1\;\; +0{,}0362]$ (polo próximo de zero: comportamento quase estático $y \approx 0{,}12\,u$).
- **Filtro de Kalman (Passo 4, $T_s = 20\,\text{ms}$)**:
  - Reproduz exatamente a leitura do `motorlinear.m`: com `Q=0.01*s2, R=1*s2` confia no modelo (`K = 0.010`, cobertura `22.0%`); com `Q=s2, R=(0.01 ms)^2` (calibrado) atinge `RMSE = 0.0098 ms`, `K = 0.986` e cobertura de $2\sigma$ de **`95.6%`**.
