# Auditoria de Prestação de Contas Eleitorais — Priorização com IA

Sistema de priorização de auditorias eleitorais usando aprendizado de máquina sobre dados abertos do TSE. O modelo analisa o comportamento financeiro de todos os candidatos das eleições municipais de 2024 no Paraná e entrega uma lista ordenada de quem tem o perfil mais atípico — ajudando auditores a decidir por onde começar.

> Resultados e achados em linguagem simples: [`docs/resultados.md`](docs/resultados.md)
> Cálculos, modelo e API explicados em detalhe: [`docs/metodologia.md`](docs/metodologia.md)

---

## O problema que este projeto resolve

O TSE recebe dezenas de milhares de prestações de contas por eleição. Revisar todas manualmente é inviável. A pergunta central é simples:

> **"De 30.000 candidatos, quais eu reviso primeiro?"**

Este sistema responde isso.

---

## Por que não é um detector de fraude tradicional

A maioria das pessoas imagina IA funcionando assim: você treina com dados históricos onde **já sabe a resposta** (ex: "essa conta foi reprovada, essa foi aprovada") e a IA aprende a prever casos novos.

**Isso não é possível aqui** — o TSE não publica o resultado dos julgamentos. Não existe um histórico de "aprovado/reprovado" para ensinar a IA.

A solução é usar um modelo **não supervisionado**: em vez de aprender o que é fraude, o modelo aprende o que é **comportamento normal**. Depois calcula, para cada candidato, o quanto ele se distancia desse padrão. Quem está mais distante recebe um score mais alto e sobe no ranking de prioridade.

O modelo não emite veredicto. Ele só ordena — a decisão sobre irregularidade cabe ao auditor humano.

---

## Como funciona o pipeline

```
Dados brutos do TSE (receitas + despesas)
           ↓
   extract_features.py
   Agrega por candidato → 15 indicadores por pessoa
           ↓
      ia_model.py
   Isolation Forest aprende o padrão normal
   Gera score de anomalia para cada candidato
           ↓
   Ranking + gráficos + relatório
           ↓
        api.py
   Serve os scores via REST API
```

### Por que Isolation Forest?

O algoritmo constrói árvores de decisão aleatórias e mede o quanto cada candidato é fácil de isolar dos demais. Candidatos com comportamento comum precisam de muitos cortes para ser separados — score baixo. Candidatos com comportamento incomum ficam isolados rapidamente — score alto.

O modelo roda **separado por cargo** (Prefeito, Vereador) para comparar candidatos dentro do mesmo grupo. Isso garante que um prefeito de capital com campanha milionária não apareça como anômalo só pelo tamanho — ele é comparado com outros prefeitos.

---

## O que é o score de anomalia

O `score_anomalia` é o número central do sistema. Ele mede o quanto um candidato se distancia do comportamento típico do seu grupo — quanto maior, mais atípico.

O algoritmo tenta isolar cada candidato dos outros com cortes aleatórios. Candidatos comuns ficam misturados com os demais e precisam de muitos cortes. Candidatos raros ficam isolados rapidamente. **Quanto menos cortes, maior o score.**

| Score | Leitura |
|---|---|
| < 0,60 | Dentro do padrão |
| 0,60 – 0,70 | Levemente atípico |
| > 0,70 | Prioritário para revisão |

O score não é probabilidade de fraude nem porcentagem — é uma posição num ranking. Só faz sentido comparando candidatos do mesmo cargo entre si.

---

## O que entra no modelo

O modelo avalia apenas **como** o dinheiro foi usado, não **quanto** havia. Usar volume absoluto faria candidatos de cidades pequenas parecerem suspeitos só por ter campanhas menores. Os 4 indicadores comportamentais:

| Indicador | O que mede | Sinal de alerta |
|---|---|---|
| `razao_pago_contratado` | Total pago ÷ total contratado | Acima de 1.0 é matematicamente impossível em condições normais |
| `razao_gasto_receita` | Total gasto ÷ total arrecadado | Muito acima de 1.0 = gastou mais do que recebeu |
| `concentracao_doador` | Maior doação ÷ receita total | Próximo de 1.0 = um único doador bancou tudo |
| `concentracao_fornecedor` | Maior despesa ÷ despesa total | Próximo de 1.0 = tudo foi para um único fornecedor |

Contagens de doadores, fornecedores e despesas também entram para capturar casos de pulverização ou concentração extremas.

---

## A API

Depois que o modelo roda e gera os scores, a API serve esses resultados para qualquer sistema consultar. Um sistema do tribunal pode perguntar `"qual o score do candidato X?"` e integrar a resposta no seu fluxo de trabalho sem precisar abrir CSVs manualmente.

```bash
# Instalar dependências e subir
pip install -r requirements.txt
uvicorn src.api:app --reload
```

| Endpoint | O que retorna |
|---|---|
| `GET /` | Resumo: total de candidatos, sinalizados, por cargo |
| `GET /candidato/{sq_candidato}` | Score + todos os indicadores de um candidato específico |
| `GET /ranking?cargo=Vereador&apenas_atipicos=true` | Lista filtrada e paginada, ordenada por score |

Documentação interativa (Swagger): `http://localhost:8000/docs`

---

## Resultados (Paraná — Eleições Municipais 2024)

| Grupo | Analisados | Sinalizados (~3%) | Sem dados declarados |
|---|---|---|---|
| Prefeito | 1.124 | 34 | 13 |
| Vereador | 28.870 | 863 | 2.701 |

Casos de destaque e interpretação completa: [`docs/resultados.md`](docs/resultados.md)

---

## Como rodar do zero

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Agregar dados por candidato
python src/extract_features.py

# 2. Treinar modelo, gerar rankings e gráficos
python src/ia_model.py

# 3. Subir a API
uvicorn src.api:app --reload
```

Para outro estado, altere `UFS = ["PR"]` em `load_data.py`. Use `None` para todos os estados.

---

## Estrutura do projeto

```
project-tse/
├── docs/
│   └── resultados.md              # achados detalhados em linguagem simples
├── dados/
│   ├── prestacao_de_contas_eleitorais_candidatos_2024/  # CSVs brutos do TSE
│   ├── features_candidatos.csv    # 1 linha por candidato com 15 indicadores
│   ├── ranking_prefeito.csv       # prefeitos ordenados por score
│   ├── ranking_vereador.csv       # vereadores ordenados por score
│   ├── sem_dados_prefeito.csv     # candidatos sem nenhum dado declarado
│   ├── sem_dados_vereador.csv
│   ├── ranking_anomalias.csv      # consolidado geral (consumido pela API)
│   ├── top10_prefeito.png         # top 10 com motivo do alerta
│   ├── top10_vereador.png
│   ├── comparacao_prefeito.png    # sinalizados vs normais
│   ├── comparacao_vereador.png
│   ├── fichas_prefeito.png        # ficha dos 3 casos mais extremos
│   ├── fichas_vereador.png
│   └── relatorio_anomalias.md
├── src/
│   ├── load_data.py               # leitura e join dos arquivos do TSE
│   ├── extract_features.py        # agregação e engenharia de features
│   ├── ia_model.py                # modelo, gráficos e relatório
│   └── api.py                     # REST API (FastAPI)
└── requirements.txt
```

---

## Limitações

- **Atípico ≠ irregular.** O modelo identifica comportamentos raros, não infrações.
- **Dados do Paraná apenas.** Troque `UFS` em `load_data.py` para expandir.
- **A IA não substitui o auditor.** Ela decide a ordem de revisão, não o resultado.
