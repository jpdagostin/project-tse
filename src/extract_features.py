import pandas as pd
from load_data import carregar


def brl_to_float(serie):
    return pd.to_numeric(
        serie.astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
        errors="coerce",
    )


def construir_features():
    receitas, despesas = carregar()

    receitas["VR_RECEITA"] = brl_to_float(receitas["VR_RECEITA"])
    despesas["VR_DESPESA_CONTRATADA"] = brl_to_float(despesas["VR_DESPESA_CONTRATADA"])
    despesas["VR_PAGTO_DESPESA"] = brl_to_float(despesas["VR_PAGTO_DESPESA"])

    cols_id = ["SQ_CANDIDATO", "NM_CANDIDATO", "SG_PARTIDO", "DS_CARGO", "SG_UF"]
    ids = pd.concat([receitas[cols_id], despesas[cols_id]]).drop_duplicates("SQ_CANDIDATO")

    # Features de RECEITAS
    rec = receitas.groupby("SQ_CANDIDATO").agg(
        receita_total=("VR_RECEITA", "sum"),
        receita_media=("VR_RECEITA", "mean"),
        receita_maxima=("VR_RECEITA", "max"),
        n_doacoes=("VR_RECEITA", "count"),
        n_doadores=("NR_CPF_CNPJ_DOADOR", "nunique"),
    ).reset_index()
    rec["concentracao_doador"] = rec["receita_maxima"] / rec["receita_total"].replace(0, pd.NA)

    # Features de DESPESAS
    desp = despesas.groupby("SQ_CANDIDATO").agg(
        despesa_total=("VR_DESPESA_CONTRATADA", "sum"),
        despesa_paga=("VR_PAGTO_DESPESA", "sum"),
        despesa_maxima=("VR_DESPESA_CONTRATADA", "max"),
        n_despesas=("VR_DESPESA_CONTRATADA", "count"),
        n_fornecedores=("NR_CPF_CNPJ_FORNECEDOR", "nunique"),
    ).reset_index()
    desp["concentracao_fornecedor"] = desp["despesa_maxima"] / desp["despesa_total"].replace(0, pd.NA)

    df = ids.merge(rec, on="SQ_CANDIDATO", how="left").merge(desp, on="SQ_CANDIDATO", how="left")

    df["razao_gasto_receita"] = df["despesa_total"] / df["receita_total"].replace(0, pd.NA)
    df["razao_pago_contratado"] = df["despesa_paga"] / df["despesa_total"].replace(0, pd.NA)
    df["saldo"] = df["receita_total"].fillna(0) - df["despesa_total"].fillna(0)

    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(0)
    return df


if __name__ == "__main__":
    df = construir_features()
    print("Features por candidato:", df.shape)
    print(df.head().to_string())
    df.to_csv("dados/features_candidatos.csv", index=False)
    print("\nSalvo em dados/features_candidatos.csv")
