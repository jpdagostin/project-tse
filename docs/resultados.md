# Resultados da Análise — Prestação de Contas Eleitorais 2024 (Paraná)

Este documento explica o que o projeto faz, como a IA funciona e o que foi encontrado — escrito para qualquer pessoa entender, sem precisar saber nada de programação ou estatística.

---

## O que este projeto faz (e o que não faz)

Este sistema **não detecta fraudes**. Ele **prioriza auditorias**.

A diferença é importante: detectar fraude exigiria saber de antemão o que é fraude — ter casos históricos julgados para ensinar a IA. O TSE não publica o resultado dos julgamentos das contas, então esse caminho não existe.

O que o sistema faz é responder uma pergunta prática:

> De 30.000 candidatos, quais um auditor deve revisar primeiro?

A IA analisa o comportamento financeiro de todos os candidatos, aprende o que é "normal" para cada cargo e aponta quem está mais distante desse padrão. Quanto mais distante, maior a prioridade de revisão.

**O auditor humano decide se há irregularidade.** A IA só organiza a fila.

---

## Como a IA aprende sem ter respostas certas

A maioria das pessoas imagina IA assim: você mostra exemplos de contas boas e ruins, ela aprende a diferença e passa a classificar casos novos. Isso é **aprendizado supervisionado** — e não funciona aqui porque não temos os rótulos "bom/ruim".

O que usamos é **aprendizado não supervisionado**. O algoritmo (Isolation Forest) funciona assim:

1. Olha todos os candidatos do mesmo cargo de uma vez
2. Tenta isolar cada candidato do resto usando cortes aleatórios
3. Candidatos com comportamento comum são difíceis de isolar — precisam de muitos cortes
4. Candidatos com comportamento raro ficam isolados rapidamente — poucos cortes bastam
5. Quanto mais fácil de isolar, maior o **score de anomalia**

Não há certo ou errado — só "parecido com os outros" ou "diferente dos outros".

---

## O que foi analisado

Dados públicos do TSE das **eleições municipais de 2024 no Paraná**. Todo candidato é obrigado a declarar quanto arrecadou em doações e quanto gastou na campanha. O TSE disponibiliza três arquivos por estado:

- **Receitas**: cada doação recebida, com valor e identificação do doador
- **Despesas contratadas**: cada gasto comprometido, com valor e fornecedor
- **Despesas pagas**: os pagamentos efetivamente realizados

Esses três arquivos foram cruzados e agregados para gerar **15 indicadores por candidato**.

---

## O que é o score de anomalia

O **score de anomalia** é o número central do projeto. Ele diz o quanto um candidato é diferente do comportamento típico do seu grupo.

O algoritmo tenta isolar cada candidato dos outros usando cortes aleatórios — imagine separar um ponto num gráfico dos demais. Candidatos com comportamento comum ficam misturados com muitos outros e precisam de muitos cortes para ficar sozinhos. Candidatos com comportamento raro ficam isolados rapidamente, com poucos cortes.

**Quanto menos cortes foram necessários, maior o score.**

### Como interpretar

| Score | Significado prático |
|---|---|
| Abaixo de 0,60 | Comportamento dentro do padrão do grupo |
| Entre 0,60 e 0,70 | Levemente fora do padrão |
| Acima de 0,70 | Claramente atípico — candidato prioritário para revisão |
| Acima de 0,80 | Comportamento muito raro no grupo |

No projeto, os scores ficaram entre ~0,55 e ~0,85. O Ailton da Silva Nantes obteve **0,729** — o maior entre todos os 28.870 vereadores do PR.

### O que o score não é

- **Não é probabilidade de fraude.** Um score de 0,73 não significa 73% de chance de irregularidade.
- **Não é uma porcentagem.** O valor em si não tem significado absoluto.
- **Só faz sentido comparando candidatos do mesmo cargo entre si.** Um score de 0,70 entre prefeitos é diferente de 0,70 entre vereadores.

Na prática, o score é uma **posição num ranking**: serve para ordenar quem deve ser revisado primeiro, não para emitir veredicto.

---

## Os 4 indicadores mais importantes

O modelo não usa o valor absoluto das campanhas — um candidato com R$200 e um com R$2 milhões são julgados pelo mesmo critério. O que importa é o **comportamento**:

### 1. Pago ÷ Contratado (`razao_pago_contratado`)
Quanto do que foi contratado foi realmente pago. O valor esperado é **1.0** (pagou exatamente o que contratou). Acima de 1.0 é matematicamente impossível em condições normais — significa que os pagamentos declarados excedem o valor dos contratos registrados.

### 2. Gasto ÷ Arrecadado (`razao_gasto_receita`)
Quanto do que arrecadou foi efetivamente gasto. O valor típico é entre **0.7 e 1.0**. Acima de 1.0 significa que o candidato gastou mais do que recebeu (de onde veio o dinheiro?). Próximo de zero com receita positiva significa que arrecadou mas não declarou nenhum gasto.

### 3. Concentração de doador (`concentracao_doador`)
Qual fração da receita total veio do maior doador individual. **0.0** = receitas completamente distribuídas. **1.0** = um único doador bancou 100% da campanha. O valor típico entre vereadores é ~55%.

### 4. Concentração de fornecedor (`concentracao_fornecedor`)
O mesmo raciocínio do lado das despesas. **1.0** = toda a verba de campanha foi para um único fornecedor. O valor típico é ~40%.

---

## Números gerais

| Grupo | Candidatos com dados | Sinalizados (~3%) | Sem dados declarados |
|---|---|---|---|
| Prefeito | 1.124 | 34 | 13 |
| Vereador | 28.870 | 863 | 2.701 |

Os **2.714 candidatos sem dados** (zero receita e zero despesa) são separados antes do modelo rodar e listados em arquivo próprio — a ausência de qualquer prestação de contas já é uma irregularidade administrativa independente.

---

## O que os gráficos mostram

### `top10_<cargo>.png`
Os 10 candidatos com maior score de anomalia, com o motivo do alerta escrito ao lado de cada barra. Quanto maior a barra vermelha, mais o candidato se distancia do comportamento típico do grupo.

### `comparacao_<cargo>.png`
Quatro painéis comparando a mediana dos candidatos sinalizados (vermelho) com os normais (azul) nos 4 indicadores principais. Mostra qual comportamento está puxando os alertas para aquele cargo.

### `fichas_<cargo>.png`
Ficha detalhada dos 3 casos mais extremos. Cada barra mostra quantas vezes o valor do candidato supera a mediana do grupo — a linha pontilhada marca o "típico". Barras vermelhas à direita da linha = acima do padrão naquele indicador.

---

## Achados — Prefeitos

### Padrão mais comum: arrecadou mas não declarou gastos

Vários prefeitos aparecem no topo porque receberam doações e declararam zero despesas. Prefeitos típicos gastam ~99% do que arrecadam. Zero gastos com receita positiva indica que as despesas foram realizadas mas não registradas, ou que o dinheiro foi devolvido sem declaração.

Exemplos: Cleuza de Freitas Lima (PODE), Adriano Teixeira (PCO), Marcio Aparecido Peixoto (PRTB).

### Padrão secundário: 100% das despesas em um único fornecedor

Roberto Munhoz (UNIÃO) e Fabio Junior Polidoro (PL) destinaram toda a verba de campanha para uma única empresa. Entre prefeitos do PR, o típico é que o maior fornecedor receba ~40% das despesas totais. Concentrar 100% elimina qualquer comparação de preços.

### Caso de maior score: Eduardo Pimentel Slaviero (PSD) — Prefeito de Curitiba

| Indicador | Valor | Valor típico |
|---|---|---|
| Receita total | R$ 16.424.031 | — |
| Despesa total contratada | R$ 15.809.534 | — |
| Total pago | R$ 98.738.745 | — |
| **Pago ÷ Contratado** | **6,2x** | ~1,4x |

Pagou R$98 milhões com R$15 milhões declarados em contratos. O sinal mais forte da análise de prefeitos. Uma explicação possível são parcelamentos de contratos anteriores não cruzados corretamente entre os arquivos do TSE — mas é exatamente o tipo de caso que um auditor deveria verificar primeiro.

---

## Achados — Vereadores

### O que diferencia os sinalizados dos normais

| Indicador | Vereadores normais | Vereadores sinalizados |
|---|---|---|
| Pago ÷ Contratado | 1,00x | **1,33x** |
| Gasto ÷ Arrecadado | 0,57x | **0,86x** |
| Concentração doador | 56% | 38% |
| Concentração fornecedor | 41% | 16% |

O sinal mais forte entre vereadores é o pagamento acima do contratado: a mediana dos sinalizados é 33% acima de 1.0, enquanto os normais estão exatamente em 1.0.

### Caso mais relevante: Ailton da Silva Nantes (PL)

| Indicador | Valor | O que significa |
|---|---|---|
| Receita total | R$ 125.571 | — |
| Despesa contratada | R$ 120.205 | — |
| **Total pago** | **R$ 735.602** | **6,1x mais do que contratou** |
| Concentração doador | 80% | 80% das receitas de 1 doador |

Dois sinais combinados: pagamento muito acima do contratado e dependência forte de um único financiador. É o candidato com maior score de anomalia entre todos os vereadores do PR.

### Caso com sinais combinados: Carlise Aparecida Kwiatkowski (PL)

| Indicador | Valor |
|---|---|
| Receita total | R$ 522.783 |
| Despesa contratada | R$ 511.680 |
| **Total pago** | **R$ 1.533.737 (3,0x mais)** |
| **Concentração doador** | **96%** |

96% das receitas vieram de um único doador, e os pagamentos foram 3x o valor contratado. A combinação dos dois sinais é rara mesmo entre os candidatos sinalizados.

---

## A API — para que serve

Depois que o modelo roda e gera os scores, a API permite que qualquer sistema consulte os resultados sem abrir CSVs. Um sistema do tribunal pode perguntar em tempo real:

```
GET /candidato/160002069601
→ retorna score, posição no ranking e todos os indicadores do Ailton
```

```
GET /ranking?cargo=Vereador&apenas_atipicos=true&limit=10
→ retorna os 10 vereadores mais atípicos
```

O modelo não roda em tempo real — os scores são pré-calculados quando os dados do TSE ficam disponíveis (após cada eleição) e armazenados. A API serve esses resultados.

---

## Por que os resultados fazem sentido

**Pago/contratado > 1.0** é impossível em condições normais. Você não pode pagar mais do que o contrato que assinou. Quando aparece nos dados, pode indicar: pagamentos sem contrato registrado, parcelamentos de contratos anteriores lançados no período errado, ou simplesmente inconsistência entre os dois arquivos do TSE que precisam de investigação.

**Concentração de doador próxima de 1.0** significa dependência de um único financiador. A legislação eleitoral limita o valor por doador justamente para evitar que um candidato seja capturado por interesses privados. Alta concentração justifica verificar se o limite legal foi respeitado.

**Zero gastos com receita positiva** é omissão na prestação de contas. O dinheiro entrou, mas para onde foi não está declarado.

---

## Limitações

- **Atípico não significa ilegal.** Situações legítimas como parcelamentos, antecipações e devoluções podem gerar indicadores altos.
- **Dados do Paraná apenas.** O modelo foi treinado e testado no PR. O mesmo padrão pode ou não se repetir em outros estados.
- **A IA não substitui o auditor.** Ela decide a ordem de revisão, não o resultado da análise.
- **Razão pago/contratado > 1.0 pode ter explicação técnica** nos dados do TSE: o arquivo de pagamentos registra parcelas individuais que, somadas, podem superar o valor de contrato declarado se houver juros, multas ou aditivos não registrados nas despesas contratadas.
