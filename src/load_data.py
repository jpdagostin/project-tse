from pathlib import Path
import pandas as pd

PASTA = Path("dados/prestacao_de_contas_eleitorais_candidatos_2024")
UFS = ["PR"]   # estados a carregar; use None para todos os estados


def _ler_grupo(prefixo):
    arquivos = sorted(PASTA.glob(f"{prefixo}_*.csv"))
    if UFS is not None:
        arquivos = [a for a in arquivos if a.stem.split("_")[-1] in UFS]
    if not arquivos:
        raise FileNotFoundError(f"Nada encontrado para '{prefixo}' em {PASTA}")
    print(f"  lendo {len(arquivos)} arquivo(s): {[a.name for a in arquivos]}")
    return pd.concat(
        [pd.read_csv(a, sep=";", encoding="latin-1", low_memory=False) for a in arquivos],
        ignore_index=True,
    )


def carregar():
    receitas = _ler_grupo("receitas_candidatos_2024")

    contratadas = _ler_grupo("despesas_contratadas_candidatos_2024")
    pagas = _ler_grupo("despesas_pagas_candidatos_2024")

    # Agrega pagamentos por despesa para obter VR_PAGTO_DESPESA por SQ_DESPESA
    pagamentos = (
        pagas.groupby("SQ_DESPESA")["VR_PAGTO_DESPESA"]
        .sum()
        .reset_index()
    )
    despesas = contratadas.merge(pagamentos, on="SQ_DESPESA", how="left")

    return receitas, despesas
