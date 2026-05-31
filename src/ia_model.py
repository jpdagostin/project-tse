import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import IsolationForest
import shap

CONTAMINATION = 0.03
N_ESTIMATORS  = 300
RANDOM_STATE  = 42
OUTPUT_DIR    = Path("dados")

COLS_ID = ["SQ_CANDIDATO", "NM_CANDIDATO", "SG_PARTIDO", "DS_CARGO", "SG_UF"]
COLS_LOG = [
    "receita_total", "receita_media", "receita_maxima",
    "despesa_total", "despesa_paga", "despesa_maxima",
    "n_doacoes", "n_doadores", "n_despesas", "n_fornecedores",
]
COLS_SHOW = COLS_ID + [
    "receita_total", "despesa_total", "despesa_paga",
    "razao_gasto_receita", "razao_pago_contratado",
    "concentracao_doador", "score_anomalia",
]

def motivo_alerta(row):
    """Gera uma frase explicando por que o candidato foi sinalizado."""
    motivos = []
    if row["razao_pago_contratado"] > 1.2:
        motivos.append(f"pagou {row['razao_pago_contratado']:.1f}x mais do que contratou")
    if row["concentracao_doador"] >= 1.0:
        motivos.append("100% das receitas vieram de 1 doador")
    elif row["concentracao_doador"] > 0.7:
        motivos.append(f"{row['concentracao_doador']:.0%} das receitas vieram de 1 doador")
    if row["razao_gasto_receita"] > 1.1:
        motivos.append(f"gastou {row['razao_gasto_receita']:.1f}x mais do que arrecadou")
    if row["razao_gasto_receita"] < 0.1 and row["receita_total"] > 0:
        motivos.append("arrecadou mas não declarou gastos")
    if row["despesa_total"] == 0 and row["receita_total"] > 0:
        motivos.append("arrecadou mas não declarou gastos")
    if row["n_fornecedores"] > 0 and row["concentracao_fornecedor"] >= 1.0:
        motivos.append("100% das despesas em 1 fornecedor")
    elif row["n_fornecedores"] > 0 and row["concentracao_fornecedor"] > 0.7:
        motivos.append(f"{row['concentracao_fornecedor']:.0%} das despesas em 1 fornecedor")
    if row["saldo"] < -row["receita_total"] * 0.5 and row["receita_total"] > 0:
        motivos.append(f"saldo negativo de R$ {abs(row['saldo']):,.0f}")
    if not motivos:
        # fallback: descreve o indicador com maior desvio relativo
        candidato = {
            "pago/contratado": row["razao_pago_contratado"],
            "gasto/arrecadado": row["razao_gasto_receita"],
            "conc. doador": row["concentracao_doador"],
        }
        pior = max(candidato, key=lambda k: abs(candidato[k] - 1))
        motivos.append(f"{pior} = {candidato[pior]:.2f} (incomum para o grupo)")
    return " · ".join(motivos[:2])


# Features que entram no modelo — apenas comportamentais (ratios, concentrações, contagens)
# Valores monetários absolutos ficam de fora: R$200 não é anomalia, comportamento suspeito é.
FEATURES_MODELO = [
    "razao_pago_contratado",   # pagou mais do que contratou?
    "razao_gasto_receita",     # gastou mais do que arrecadou?
    "concentracao_doador",     # tudo veio de 1 doador?
    "concentracao_fornecedor", # tudo foi para 1 fornecedor?
    "n_doadores",              # quantos doadores diferentes?
    "n_fornecedores",          # quantos fornecedores diferentes?
    "n_despesas",              # quantas despesas declaradas?
]

def preparar_X(df_grupo):
    X = df_grupo[FEATURES_MODELO].replace([np.inf, -np.inf], np.nan).fillna(0).copy()
    for col in ["n_doadores", "n_fornecedores", "n_despesas"]:
        X[col] = np.log1p(X[col])
    return X, FEATURES_MODELO


def grafico_top10_com_motivo(ranking, cargo, nome_arquivo):
    """Top 10 mais atípicos com o motivo do alerta escrito na barra."""
    top = ranking.head(10).copy()
    top["motivo"] = top.apply(motivo_alerta, axis=1)
    top["label"]  = top["NM_CANDIDATO"].str.title() + " (" + top["SG_PARTIDO"] + ")"

    fig, ax = plt.subplots(figsize=(13, 7))
    y_pos = range(len(top))

    ax.barh(list(y_pos), top["score_anomalia"].values, color="#d62728", alpha=0.85)

    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(0.005, i, f"  {row['label']}", va="center", ha="left",
                fontsize=9, fontweight="bold", color="white")
        ax.text(row["score_anomalia"] + 0.002, i, row["motivo"],
                va="center", ha="left", fontsize=8, color="#333333")

    ax.set_yticks([])
    ax.set_xlabel("Score de anomalia — quanto maior, mais atípico em relação ao grupo", fontsize=10)
    ax.set_title(
        f"Top 10 {cargo}s com perfil financeiro mais atípico\n"
        f"(comparados apenas com outros {cargo.lower()}s do PR — eleições municipais 2024)",
        fontsize=12, fontweight="bold"
    )
    ax.set_xlim(0, top["score_anomalia"].max() * 1.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"top10_{nome_arquivo}.png", dpi=130, bbox_inches="tight")
    plt.close()


def grafico_comparacao(ranking, cargo, nome_arquivo):
    """Compara a mediana dos atípicos vs normais nas 4 features mais relevantes."""
    atipicos = ranking[ranking["atipico"] == 1]
    normais  = ranking[ranking["atipico"] == 0]

    metricas = [
        ("razao_pago_contratado", "Pago ÷ Contratado",    "Esperado: ~1.0\nAcima = pagou mais do que declarou contratar"),
        ("concentracao_doador",   "Concentração de doador", "Quanto das receitas veio\nde um único doador (0=nenhum, 1=tudo)"),
        ("razao_gasto_receita",   "Gasto ÷ Arrecadado",   "Esperado: ~0.9\nAcima de 1 = gastou mais do que recebeu"),
        ("concentracao_fornecedor","Concentração de fornecedor","Quanto das despesas foi\npara um único fornecedor"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15, 6))
    fig.suptitle(
        f"O que diferencia os sinalizados dos candidatos normais — {cargo}\n"
        "(barras mostram a mediana de cada grupo; vermelho = sinalizado, azul = normal)",
        fontsize=11, fontweight="bold"
    )

    for ax, (col, titulo, descricao) in zip(axes, metricas):
        med_n = normais[col].replace([np.inf, -np.inf], np.nan).median()
        med_a = atipicos[col].replace([np.inf, -np.inf], np.nan).median()
        bars = ax.bar(["Normal", "Sinalizado"], [med_n, med_a],
                      color=["#aec7e8", "#d62728"], width=0.5)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10, fontweight="bold")
        ax.set_title(titulo, fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel(descricao, fontsize=8, color="#555555")
        topo = max(med_n, med_a) * 1.5 + 0.01
        ax.set_ylim(0, topo)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_yticks([])

        # seta indicando qual lado é "mais suspeito"
        if med_a > med_n * 1.05:
            ax.annotate("↑ mais alto\nnos sinalizados", xy=(1, med_a), xytext=(1.3, med_a * 1.1),
                        fontsize=7, color="#d62728", ha="center")
        elif med_a < med_n * 0.95:
            ax.annotate("↓ mais baixo\nnos sinalizados", xy=(1, med_a), xytext=(1.3, med_a * 0.5 + 0.05),
                        fontsize=7, color="#d62728", ha="center")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"comparacao_{nome_arquivo}.png", dpi=130, bbox_inches="tight")
    plt.close()


def grafico_fichas(ranking, cargo, nome_arquivo):
    """
    Ficha dos top 3: cada métrica mostrada como múltiplo da mediana do grupo.
    Ex: barra de 3.0x significa que o candidato tem 3x o valor típico do grupo.
    Isso coloca dinheiro e ratios na mesma escala visual.
    """
    med = ranking.median(numeric_only=True)
    top3 = ranking.head(3)

    # Apenas os 4 ratios comportamentais — contagens e valores monetários distorcem a escala
    metricas = [
        ("razao_pago_contratado",  "Pago ÷ Contratado",       lambda v: f"{v:.2f}x  (normal≈1.0)"),
        ("razao_gasto_receita",    "Gasto ÷ Arrecadado",      lambda v: f"{v:.2f}x  (normal≈0.9)"),
        ("concentracao_doador",    "Concentração de doador",  lambda v: f"{v:.0%}  (normal≈55%)"),
        ("concentracao_fornecedor","Concentração fornecedor", lambda v: f"{v:.0%}  (normal≈40%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 7))
    fig.suptitle(
        f"Ficha dos 3 casos mais atípicos — {cargo}\n"
        "Cada barra mostra quantas vezes o valor do candidato supera a mediana do grupo  "
        "(barra na linha 1.0 = igual à média)",
        fontsize=11, fontweight="bold"
    )

    for ax, (_, row) in zip(axes, top3.iterrows()):
        labels    = [m[1] for m in metricas]
        vals_raw  = [max(row[m[0]], 0) if not np.isnan(row[m[0]]) else 0 for m in metricas]
        med_vals  = [max(med[m[0]], 0) if not np.isnan(med[m[0]]) else 1  for m in metricas]

        # normalizar: candidato ÷ mediana (1.0 = igual à mediana do grupo)
        multiplos = [v / m if m > 0 else 0 for v, m in zip(vals_raw, med_vals)]
        y = list(range(len(metricas)))

        # cor: vermelho se > 1.5x ou < 0.3x a mediana, cinza caso contrário
        cores = ["#d62728" if (mp > 1.5 or mp < 0.3) else "#aec7e8" for mp in multiplos]

        ax.barh(y, multiplos, color=cores, alpha=0.85)
        ax.axvline(x=1.0, color="#555", linestyle="--", linewidth=1.2, label="mediana do grupo")

        for i, (m, vr, mp) in enumerate(zip(metricas, vals_raw, multiplos)):
            label_val = m[2](vr)
            ax.text(max(multiplos) * 0.03 + 0.05, i,
                    f"  {label_val}", va="center", fontsize=7.5,
                    color="white" if mp > 0.4 else "#333", fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Múltiplo da mediana do grupo\n(1.0 = típico  |  2.0 = o dobro do típico)", fontsize=8)
        ax.set_xlim(0, max(max(multiplos) * 1.3, 2.0))
        ax.spines[["top", "right"]].set_visible(False)

        motivo = motivo_alerta(row)
        nome   = row["NM_CANDIDATO"].title()
        ax.set_title(
            f"{nome}  ({row['SG_PARTIDO']}) · score {row['score_anomalia']:.3f}\n"
            f"Receita: R$ {row['receita_total']:,.0f}  |  Despesa: R$ {row['despesa_total']:,.0f}  |  Pago: R$ {row['despesa_paga']:,.0f}\n"
            f"Alerta: {motivo}",
            fontsize=8, fontweight="bold", pad=10
        )

    axes[0].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"fichas_{nome_arquivo}.png", dpi=130, bbox_inches="tight")
    plt.close()


def rodar_cargo(df_cargo, cargo):
    X, features = preparar_X(df_cargo)

    iso = IsolationForest(contamination=CONTAMINATION, n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    iso.fit(X)

    df_cargo = df_cargo.copy()
    df_cargo["atipico"]        = (iso.predict(X) == -1).astype(int)
    df_cargo["score_anomalia"] = -iso.score_samples(X)

    ranking = df_cargo.sort_values("score_anomalia", ascending=False)

    nome_arquivo = cargo.lower().replace(" ", "_").replace("/", "_")
    ranking.to_csv(OUTPUT_DIR / f"ranking_{nome_arquivo}.csv", index=False)

    explainer   = shap.TreeExplainer(iso)
    shap_values = explainer.shap_values(X)
    shap_importance = pd.Series(np.abs(shap_values).mean(axis=0), index=features).sort_values(ascending=False)

    grafico_top10_com_motivo(ranking, cargo, nome_arquivo)
    grafico_comparacao(ranking, cargo, nome_arquivo)
    grafico_fichas(ranking, cargo, nome_arquivo)

    return ranking, shap_importance


# ── main ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(OUTPUT_DIR / "features_candidatos.csv")
cargos = sorted(df["DS_CARGO"].unique())

todos_rankings  = []
relatorio_secoes = []

print(f"Cargos encontrados: {cargos}\n")

for cargo in cargos:
    df_cargo = df[df["DS_CARGO"] == cargo].reset_index(drop=True)
    if len(df_cargo) < 30:
        print(f"[{cargo}] poucos candidatos ({len(df_cargo)}), pulando.")
        continue

    sem_dados = df_cargo[(df_cargo["receita_total"] == 0) & (df_cargo["despesa_total"] == 0)].copy()
    sem_dados["atipico"]        = 1
    sem_dados["score_anomalia"] = 0.0
    sem_dados["motivo_alerta"]  = "sem_dados_financeiros"
    df_cargo = df_cargo[(df_cargo["receita_total"] > 0) | (df_cargo["despesa_total"] > 0)].reset_index(drop=True)

    nome_arquivo = cargo.lower().replace(" ", "_").replace("/", "_")
    if len(sem_dados):
        sem_dados.to_csv(OUTPUT_DIR / f"sem_dados_{nome_arquivo}.csv", index=False)
        print(f"  [{cargo}] {len(sem_dados)} sem dados financeiros → sem_dados_{nome_arquivo}.csv")

    if len(df_cargo) < 30:
        continue

    ranking, shap_imp = rodar_cargo(df_cargo, cargo)
    todos_rankings.append(ranking)

    sinalizados = int(ranking["atipico"].sum())
    top5        = ranking[COLS_SHOW].head(5)
    top1        = ranking.iloc[0]

    print(f"[{cargo}]  total={len(df_cargo)}  sinalizados={sinalizados}")
    print(top5.to_string(index=False))
    print()

    linhas_tabela = []
    for _, row in top5.iterrows():
        linhas_tabela.append(
            f"| {row['NM_CANDIDATO']} | {row['SG_PARTIDO']} "
            f"| R$ {row['receita_total']:>14,.2f} | R$ {row['despesa_total']:>14,.2f} "
            f"| {row['razao_pago_contratado']:>6.2f}x "
            f"| {row['score_anomalia']:.4f} |"
        )
    tabela    = "\n".join(linhas_tabela)
    shap_lista = "\n".join([
        f"- `{f}` (peso médio: {v:.3f})"
        for f, v in shap_imp.head(5).items()
    ])

    secao = f"""
## {cargo}

**Candidatos analisados:** {len(df_cargo):,}
**Sinalizados como atípicos (~{CONTAMINATION:.0%}):** {sinalizados:,}

Gráficos gerados:
- `dados/top10_{nome_arquivo}.png` — top 10 com o motivo do alerta escrito em cada barra
- `dados/comparacao_{nome_arquivo}.png` — candidatos sinalizados vs normais, lado a lado
- `dados/fichas_{nome_arquivo}.png` — ficha dos 3 casos mais atípicos com seus números

### Top 5 mais atípicos

| Nome | Partido | Receita Total | Despesa Total | Pago/Contratado | Score |
|---|---|---|---|---|---|
{tabela}

### O que mais pesou nos alertas

{shap_lista}

**Caso de maior score:** {top1['NM_CANDIDATO']} ({top1['SG_PARTIDO']})
- Receita total: R$ {top1['receita_total']:,.2f}
- Despesa total: R$ {top1['despesa_total']:,.2f}
- Razão pago/contratado: {top1['razao_pago_contratado']:.2f}x
- Concentração de doador: {top1['concentracao_doador']:.2%}
"""
    relatorio_secoes.append(secao)

# ── CSV consolidado ───────────────────────────────────────────────────────────
ranking_geral = pd.concat(todos_rankings).sort_values("score_anomalia", ascending=False)
ranking_geral.to_csv(OUTPUT_DIR / "ranking_anomalias.csv", index=False)
print(f"Ranking consolidado: dados/ranking_anomalias.csv ({len(ranking_geral):,} candidatos)")

# ── Relatório markdown ────────────────────────────────────────────────────────
total_analisados  = len(ranking_geral)
total_sinalizados = int(ranking_geral["atipico"].sum())

cabecalho = f"""# Relatório de Anomalias — Prestação de Contas Eleitorais 2024 (PR)

**Fonte dos dados:** TSE — Eleições Municipais 2024 | **Estado:** Paraná (PR)
**Metodologia:** Isolation Forest, modelo separado por cargo, log-transform nas features monetárias
**Sensibilidade (`contamination`):** {CONTAMINATION:.0%} — ajuste conforme capacidade de revisão da equipe

## Resumo geral

| Métrica | Valor |
|---|---|
| Candidatos analisados | {total_analisados:,} |
| Contas sinalizadas | {total_sinalizados:,} |
| Taxa de sinalização | {total_sinalizados/total_analisados:.1%} |

> **Atípico ≠ Irregular.** O modelo prioriza contas com perfil financeiro incomum em relação
> ao grupo de mesmo cargo. A decisão sobre irregularidade cabe ao analista humano.

---
"""

with open(OUTPUT_DIR / "relatorio_anomalias.md", "w", encoding="utf-8") as f:
    f.write(cabecalho)
    f.write("\n".join(relatorio_secoes))

print("Relatório salvo em dados/relatorio_anomalias.md")
