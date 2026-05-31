import math
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query

RANKING_PATH = Path("dados/ranking_anomalias.csv")

app = FastAPI(
    title="API de Auditoria Eleitoral",
    description=(
        "Consulta scores de anomalia de candidatos das eleições municipais 2024 (PR). "
        "Dados gerados por Isolation Forest sobre prestações de contas do TSE."
    ),
    version="1.0.0",
)


def carregar_ranking() -> pd.DataFrame:
    if not RANKING_PATH.exists():
        raise RuntimeError(f"Arquivo não encontrado: {RANKING_PATH}. Rode ia_model.py primeiro.")
    df = pd.read_csv(RANKING_PATH)
    df["SQ_CANDIDATO"] = df["SQ_CANDIDATO"].astype(str)
    df = df.where(pd.notna(df), None)   # NaN → None (JSON null)
    return df


@app.on_event("startup")
def startup():
    app.state.ranking = carregar_ranking()
    print(f"Ranking carregado: {len(app.state.ranking)} candidatos")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", summary="Resumo geral da análise")
def resumo():
    """Retorna estatísticas gerais do ranking carregado."""
    df = app.state.ranking
    por_cargo = (
        df.groupby("DS_CARGO")
        .agg(
            total=("SQ_CANDIDATO", "count"),
            sinalizados=("atipico", "sum"),
            score_medio=("score_anomalia", "mean"),
            score_maximo=("score_anomalia", "max"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    return {
        "total_candidatos": len(df),
        "total_sinalizados": int(df["atipico"].sum()),
        "taxa_sinalizacao": round(df["atipico"].mean(), 4),
        "por_cargo": por_cargo,
    }


@app.get("/candidato/{sq_candidato}", summary="Score e detalhes de um candidato")
def get_candidato(sq_candidato: str):
    """
    Retorna o score de anomalia e os principais indicadores de um candidato
    identificado pelo SQ_CANDIDATO (número sequencial do TSE).
    """
    df = app.state.ranking
    row = df[df["SQ_CANDIDATO"] == sq_candidato]

    if row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Candidato {sq_candidato} não encontrado no ranking.",
        )

    r = row.iloc[0]

    # posição no ranking geral (entre todos os candidatos do mesmo cargo)
    cargo_df = df[df["DS_CARGO"] == r["DS_CARGO"]].sort_values("score_anomalia", ascending=False)
    posicao = int(cargo_df.index.get_loc(row.index[0])) + 1
    total_cargo = len(cargo_df)

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(v, 4) if isinstance(v, float) else v

    def interpretar_score(score):
        if score is None:
            return "indefinido"
        if score < 0.60:
            return "dentro do padrão"
        if score < 0.70:
            return "levemente atípico"
        if score < 0.80:
            return "claramente atípico — prioritário para revisão"
        return "muito raro no grupo"

    def interpretar_razao_pago(v):
        if v is None:
            return "sem dados"
        if v > 2.0:
            return f"pagou {v:.1f}x mais do que contratou — sinal forte"
        if v > 1.2:
            return f"pagou {v:.1f}x mais do que contratou — acima do esperado"
        if v > 0.8:
            return "dentro do esperado (próximo de 1.0)"
        return f"pagou apenas {v:.0%} do que contratou — despesas em aberto"

    def interpretar_concentracao_doador(v):
        if v is None:
            return "sem dados"
        if v >= 0.9:
            return f"{v:.0%} das receitas de 1 doador — dependência extrema"
        if v >= 0.7:
            return f"{v:.0%} das receitas de 1 doador — concentração alta (típico: ~55%)"
        if v >= 0.4:
            return f"{v:.0%} das receitas de 1 doador — dentro do padrão"
        return f"{v:.0%} das receitas de 1 doador — receitas muito distribuídas"

    def interpretar_razao_gasto(v):
        if v is None:
            return "sem dados"
        if v > 1.2:
            return f"gastou {v:.1f}x mais do que arrecadou — de onde veio o dinheiro extra?"
        if v > 0.7:
            return "dentro do esperado"
        if v == 0:
            return "arrecadou mas não declarou nenhum gasto"
        return f"gastou apenas {v:.0%} do que arrecadou"

    def interpretar_concentracao_fornecedor(v):
        if v is None:
            return "sem dados"
        if v >= 0.9:
            return f"{v:.0%} das despesas em 1 fornecedor — concentração extrema (típico: ~40%)"
        if v >= 0.7:
            return f"{v:.0%} das despesas em 1 fornecedor — concentração alta"
        return f"{v:.0%} das despesas em 1 fornecedor — dentro do padrão"

    rpc = fmt(r["razao_pago_contratado"])
    cd  = fmt(r["concentracao_doador"])
    rgr = fmt(r["razao_gasto_receita"])
    cf  = fmt(r["concentracao_fornecedor"])
    sc  = fmt(r["score_anomalia"])

    return {
        "identificacao": {
            "sq_candidato": r["SQ_CANDIDATO"],
            "nome": r["NM_CANDIDATO"],
            "partido": r["SG_PARTIDO"],
            "cargo": r["DS_CARGO"],
            "uf": r["SG_UF"],
        },
        "score": {
            "valor": sc,
            "interpretacao": interpretar_score(sc),
            "atipico": bool(r["atipico"]),
            "posicao_no_cargo": f"{posicao} de {total_cargo}",
        },
        "indicadores_financeiros": {
            "receita_total": fmt(r["receita_total"]),
            "despesa_total": fmt(r["despesa_total"]),
            "despesa_paga": fmt(r["despesa_paga"]),
            "saldo": fmt(r["saldo"]),
        },
        "indicadores_comportamentais": {
            "razao_pago_contratado": {
                "valor": rpc,
                "referencia": "esperado: ~1.0",
                "interpretacao": interpretar_razao_pago(rpc),
            },
            "razao_gasto_receita": {
                "valor": rgr,
                "referencia": "esperado: 0.7 a 1.0",
                "interpretacao": interpretar_razao_gasto(rgr),
            },
            "concentracao_doador": {
                "valor": cd,
                "referencia": "típico: ~0.55",
                "interpretacao": interpretar_concentracao_doador(cd),
            },
            "concentracao_fornecedor": {
                "valor": cf,
                "referencia": "típico: ~0.40",
                "interpretacao": interpretar_concentracao_fornecedor(cf),
            },
            "n_doadores": fmt(r["n_doadores"]),
            "n_fornecedores": fmt(r["n_fornecedores"]),
        },
    }


@app.get("/ranking", summary="Lista de candidatos ordenados por score")
def get_ranking(
    cargo: str = Query(None, description="Filtrar por cargo: 'Prefeito' ou 'Vereador'"),
    partido: str = Query(None, description="Filtrar por sigla do partido (ex: 'PL')"),
    apenas_atipicos: bool = Query(False, description="Se true, retorna apenas os sinalizados"),
    limit: int = Query(20, ge=1, le=500, description="Número máximo de resultados (máx. 500)"),
    offset: int = Query(0, ge=0, description="Número de registros para pular (paginação)"),
):
    """
    Retorna candidatos ordenados do mais atípico para o menos atípico.
    Permite filtrar por cargo, partido e apenas sinalizados.
    """
    df = app.state.ranking.sort_values("score_anomalia", ascending=False)

    if cargo:
        df = df[df["DS_CARGO"].str.lower() == cargo.lower()]
    if partido:
        df = df[df["SG_PARTIDO"].str.upper() == partido.upper()]
    if apenas_atipicos:
        df = df[df["atipico"] == 1]

    total = len(df)
    pagina = df.iloc[offset : offset + limit]

    registros = []
    for _, r in pagina.iterrows():
        registros.append({
            "sq_candidato": r["SQ_CANDIDATO"],
            "nome": r["NM_CANDIDATO"],
            "partido": r["SG_PARTIDO"],
            "cargo": r["DS_CARGO"],
            "atipico": bool(r["atipico"]),
            "score_anomalia": round(r["score_anomalia"], 4),
            "razao_pago_contratado": round(r["razao_pago_contratado"], 4) if r["razao_pago_contratado"] is not None else None,
            "concentracao_doador": round(r["concentracao_doador"], 4) if r["concentracao_doador"] is not None else None,
        })

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "resultados": registros,
    }
