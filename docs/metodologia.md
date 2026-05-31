# Metodologia — Como o sistema funciona

Este documento explica em detalhes como cada cálculo é feito, como o modelo toma decisões e como a API interpreta os resultados. É voltado para quem quer entender o projeto a fundo — desenvolvedores, pesquisadores ou auditores técnicos.

---

## Visão geral do pipeline

```
1. Dados brutos do TSE (3 arquivos CSV por estado)
         ↓
2. load_data.py — leitura e join dos arquivos
         ↓
3. extract_features.py — agregação por candidato
         ↓
4. ia_model.py — treinamento do modelo e geração de scores
         ↓
5. api.py — exposição dos resultados via REST
```

---

## Etapa 1 — Leitura dos dados (`load_data.py`)

### Arquivos utilizados

| Arquivo TSE | Conteúdo | Chave de join |
|---|---|---|
| `receitas_candidatos_2024_<UF>.csv` | Uma linha por doação recebida | `SQ_CANDIDATO` |
| `despesas_contratadas_candidatos_2024_<UF>.csv` | Uma linha por despesa comprometida | `SQ_CANDIDATO`, `SQ_DESPESA` |
| `despesas_pagas_candidatos_2024_<UF>.csv` | Uma linha por pagamento realizado | `SQ_DESPESA` |

### Join entre despesas contratadas e pagas

Os arquivos de despesas contratadas e despesas pagas são dois arquivos separados no TSE. Para obter o total pago por despesa, é feito um `groupby` no arquivo de pagamentos pela coluna `SQ_DESPESA` (identificador único de despesa), somando os valores de `VR_PAGTO_DESPESA`. O resultado é então unido ao arquivo de contratadas via `merge` na mesma chave.

```python
pagamentos = pagas.groupby("SQ_DESPESA")["VR_PAGTO_DESPESA"].sum().reset_index()
despesas = contratadas.merge(pagamentos, on="SQ_DESPESA", how="left")
```

Isso garante que cada linha de despesa contratada receba o total que foi efetivamente pago para aquela despesa.

### Conversão de valores monetários

Os valores do TSE vêm em formato textual brasileiro (`"1.234,56"`). A função `brl_to_float` remove os pontos de milhar, substitui a vírgula por ponto e converte para `float`:

```python
"1.234,56" → remove "." → "1234,56" → troca "," por "." → "1234.56" → float
```

---

## Etapa 2 — Construção dos indicadores (`extract_features.py`)

Os dados transacionais (uma linha por doação ou despesa) são agregados para gerar **um único registro por candidato** com 15 indicadores.

### Indicadores de receita

| Indicador | Cálculo | Descrição |
|---|---|---|
| `receita_total` | `SUM(VR_RECEITA)` | Soma de todas as doações recebidas |
| `receita_media` | `MEAN(VR_RECEITA)` | Valor médio por transação de receita |
| `receita_maxima` | `MAX(VR_RECEITA)` | Maior doação individual |
| `n_doacoes` | `COUNT(VR_RECEITA)` | Número de transações de receita |
| `n_doadores` | `NUNIQUE(NR_CPF_CNPJ_DOADOR)` | Número de doadores únicos (CPF/CNPJ distintos) |
| `concentracao_doador` | `receita_maxima / receita_total` | Fração da receita total representada pela maior doação única |

### Indicadores de despesa

| Indicador | Cálculo | Descrição |
|---|---|---|
| `despesa_total` | `SUM(VR_DESPESA_CONTRATADA)` | Soma de todas as despesas contratadas |
| `despesa_paga` | `SUM(VR_PAGTO_DESPESA)` | Soma de todos os pagamentos efetivados |
| `despesa_maxima` | `MAX(VR_DESPESA_CONTRATADA)` | Maior despesa individual |
| `n_despesas` | `COUNT(VR_DESPESA_CONTRATADA)` | Número de despesas declaradas |
| `n_fornecedores` | `NUNIQUE(NR_CPF_CNPJ_FORNECEDOR)` | Número de fornecedores únicos |
| `concentracao_fornecedor` | `despesa_maxima / despesa_total` | Fração da despesa total representada pela maior despesa única |

### Indicadores derivados

| Indicador | Fórmula | Valor esperado |
|---|---|---|
| `razao_gasto_receita` | `despesa_total / receita_total` | 0.7 a 1.0 |
| `razao_pago_contratado` | `despesa_paga / despesa_total` | ~1.0 |
| `saldo` | `receita_total - despesa_total` | Positivo ou próximo de zero |

### Tratamento de candidatos sem dados

Candidatos com `receita_total = 0` E `despesa_total = 0` são separados antes do modelo. Eles não têm comportamento financeiro para comparar — são listados em `sem_dados_<cargo>.csv`. Os demais (que têm pelo menos receita ou despesa maior que zero) seguem para o modelo.

---

## Etapa 3 — O modelo (`ia_model.py`)

### Por que Isolation Forest

O Isolation Forest é um algoritmo de detecção de anomalias não supervisionado — não precisa de dados rotulados. Ele se baseia no princípio de que comportamentos anômalos são raros e diferentes, portanto mais fáceis de isolar.

O algoritmo constrói 300 árvores independentes. Em cada árvore, ele tenta isolar **todos os candidatos ao mesmo tempo** usando perguntas aleatórias sobre os indicadores — qual indicador perguntar e qual valor usar como corte são escolhidos aleatoriamente a cada pergunta.

Para cada candidato, o algoritmo registra quantas perguntas foram necessárias para isolá-lo naquela árvore. Depois de 300 árvores, tira a média desse número para cada candidato.

- **Candidato normal** → em quase todas as 300 árvores precisou de muitas perguntas → média alta → score baixo
- **Candidato anômalo** → em quase todas as 300 árvores ficou sozinho rápido → média baixa → score alto

A aleatoriedade garante que o resultado não dependa de uma única sequência de perguntas — 300 tentativas diferentes chegam ao mesmo candidato como anômalo consistentemente.

### Cálculo do score

O score de anomalia de um candidato é calculado como:

```
score = -score_samples(X)
```

Onde `score_samples` do scikit-learn retorna valores entre -0.5 e 0.5:
- Próximo de 0.5 → mais normal
- Próximo de -0.5 → mais anômalo

Ao negar o valor (`-score_samples`), invertemos a escala:
- **Score alto → mais atípico** (mais fácil de compreender)

Na prática, os scores no projeto ficam entre ~0.55 e ~0.85.

### Por que apenas features comportamentais

O modelo usa apenas 4 indicadores comportamentais (mais 3 de contagem), excluindo valores monetários absolutos como `receita_total` e `despesa_total`. O motivo é **escala**: um vereador com R$200 de campanha não deveria parecer anômalo só por ter menos dinheiro que um com R$200.000. O que importa é o comportamento — como o dinheiro foi usado, não quanto havia.

Features usadas no modelo:

```python
FEATURES_MODELO = [
    "razao_pago_contratado",
    "razao_gasto_receita",
    "concentracao_doador",
    "concentracao_fornecedor",
    "n_doadores",        # aplicado log1p antes de entrar no modelo
    "n_fornecedores",    # aplicado log1p antes de entrar no modelo
    "n_despesas",        # aplicado log1p antes de entrar no modelo
]
```

### Por que log nas contagens

As contagens (`n_doadores`, `n_fornecedores`, `n_despesas`) têm distribuição assimétrica — a maioria tem valores baixos e poucos têm valores muito altos. Aplicar `log1p` (logaritmo de x+1) comprime essa escala sem perder a informação da diferença relativa. Candidatos com 1 e 10 fornecedores ficam mais separados proporcionalmente do que candidatos com 100 e 109.

### Por que modelos separados por cargo

Um prefeito de capital tem naturalmente mais doadores, mais despesas e comportamento financeiro mais complexo que um vereador de cidade pequena. Se todos entrassem no mesmo modelo, prefeitos pareceriam anômalos só pelo volume. Modelos separados garantem que cada candidato é comparado apenas com seus pares.

### O parâmetro `contamination`

O parâmetro `contamination=0.03` instrui o modelo a classificar como atípicos os ~3% com menor profundidade de isolamento. Não é um valor com significado estatístico absoluto — é uma escolha operacional que define o tamanho da lista de priorização. Para uma equipe de auditoria maior, pode-se aumentar para 0.05 (5%). Para revisão mais seletiva, usar 0.01 (1%).

---

## Etapa 4 — Como a API interpreta os valores (`api.py`)

### Score de anomalia

| Faixa | Texto retornado pela API |
|---|---|
| < 0.60 | "dentro do padrão" |
| 0.60 – 0.70 | "levemente atípico" |
| 0.70 – 0.80 | "claramente atípico — prioritário para revisão" |
| > 0.80 | "muito raro no grupo" |

### Razão pago ÷ contratado

| Valor | Texto retornado |
|---|---|
| > 2.0 | "pagou Nx mais do que contratou — sinal forte" |
| 1.2 a 2.0 | "pagou Nx mais do que contratou — acima do esperado" |
| 0.8 a 1.2 | "dentro do esperado (próximo de 1.0)" |
| < 0.8 | "pagou apenas X% do que contratou — despesas em aberto" |

O valor de referência é **1.0** — pagou exatamente o que contratou. Acima de 1.0 em condições normais é matematicamente impossível, pois não se pode pagar mais do que o valor do contrato assinado. Quando ocorre, pode indicar: pagamentos sem contrato correspondente, parcelamentos de contratos anteriores lançados no período errado, ou inconsistência entre os arquivos do TSE.

### Concentração de doador

| Valor | Texto retornado |
|---|---|
| ≥ 0.90 | "X% das receitas de 1 doador — dependência extrema" |
| 0.70 a 0.90 | "X% das receitas de 1 doador — concentração alta (típico: ~55%)" |
| 0.40 a 0.70 | "X% das receitas de 1 doador — dentro do padrão" |
| < 0.40 | "X% das receitas de 1 doador — receitas muito distribuídas" |

O valor de referência é **~0.55** (mediana dos vereadores do PR). A legislação eleitoral limita o valor máximo por doador justamente para evitar captura de candidatos por interesses privados.

### Razão gasto ÷ arrecadado

| Valor | Texto retornado |
|---|---|
| > 1.2 | "gastou Nx mais do que arrecadou — de onde veio o dinheiro extra?" |
| 0.7 a 1.2 | "dentro do esperado" |
| 0 (com receita > 0) | "arrecadou mas não declarou nenhum gasto" |
| < 0.7 | "gastou apenas X% do que arrecadou" |

### Concentração de fornecedor

| Valor | Texto retornado |
|---|---|
| ≥ 0.90 | "X% das despesas em 1 fornecedor — concentração extrema (típico: ~40%)" |
| 0.70 a 0.90 | "X% das despesas em 1 fornecedor — concentração alta" |
| < 0.70 | "X% das despesas em 1 fornecedor — dentro do padrão" |

---

## Limitações técnicas

### Razão pago/contratado pode ser > 1 por motivos técnicos

O arquivo de despesas pagas do TSE registra cada parcela individualmente. Se uma despesa contratada em um ciclo é paga em parcelas ao longo de múltiplos ciclos, a soma total dos pagamentos pode superar o valor declarado no arquivo de contratadas — não por irregularidade, mas por diferença de período de registro. Isso deve ser verificado manualmente antes de qualquer conclusão.

### O modelo aprende o padrão dos próprios dados

Por ser não supervisionado, o Isolation Forest aprende "normal" a partir dos próprios dados que analisa. Se a maioria dos candidatos de um estado tiver comportamento fraudulento, o modelo pode considerar isso normal e não sinalizar. O modelo é mais útil como ferramenta de triagem do que como sistema de detecção absoluta.

### Dados de um único estado

O modelo foi treinado apenas com dados do Paraná. Padrões regionais (ex: financiamento predominantemente partidário em alguns estados) podem fazer candidatos legítimos parecerem anômalos se o modelo for aplicado sem retreinamento em outros estados.
