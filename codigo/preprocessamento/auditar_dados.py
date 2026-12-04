from collections import Counter
from pathlib import Path
import re

import pandas as pd
import yaml


CAMINHO_TREINO = Path("configuracoes/treino.yaml")

PALAVRAS_PT = {
    "não", "são", "com", "dos", "das", "pelo", "pela", "mais", "também",
    "após", "até", "está", "estão", "foram", "disse", "hoje", "ainda",
    "segundo", "contra", "pode", "sem", "mas", "sobre", "entre", "como",
}
PALAVRAS_EN = {
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "was",
    "were", "are", "this", "from", "have", "has", "been", "they", "their",
    "which", "not", "by", "at", "be",
}
PALAVRAS_ES = {
    "los", "las", "del", "con", "pero", "una", "según", "están", "hacia",
    "quienes", "mientras", "también", "había", "gobierno", "año", "años",
    "dijo", "hoy", "por", "para",
}
TERMOS_SUSPEITOS = [
    "jornalismo",
    "importa",
    "author",
    "trabuco",
    "zika",
    "carnaval",
    "store",
    "crusoé",
]


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def detectar_idioma_simples(texto: str) -> str:
    tokens = re.findall(r"[a-zà-ÿ]+", texto.lower())
    if not tokens:
        return "vazio"

    qtd_pt = sum(1 for t in tokens if t in PALAVRAS_PT)
    qtd_en = sum(1 for t in tokens if t in PALAVRAS_EN)
    qtd_es = sum(1 for t in tokens if t in PALAVRAS_ES)

    if qtd_en >= 8 and qtd_en > qtd_pt:
        return "en"
    if qtd_es >= 8 and qtd_es > qtd_pt * 1.3:
        return "es"
    if qtd_pt < 5:
        return "outro"
    return "pt"


def auditar_idiomas(df: pd.DataFrame) -> None:
    print("\n=== 1. AUDITORIA DE IDIOMAS ===")
    df = df.copy()
    df["idioma_est"] = df["texto_limpo"].astype(str).map(detectar_idioma_simples)

    tabela = pd.crosstab(df["id_fonte"], df["idioma_est"])
    print(tabela.to_string())

    nao_pt = df[df["idioma_est"] != "pt"]
    if nao_pt.empty:
        print("\nNenhum artigo fora do portugues detectado.")
        return

    print(f"\nTotal fora do portugues: {len(nao_pt)} artigos. Exemplos:")
    for id_fonte, grupo in nao_pt.groupby("id_fonte"):
        print(f"  [{id_fonte}] ({len(grupo)} artigos):")
        for _, row in grupo.head(3).iterrows():
            print(f"    - ({row['idioma_est']}) {row['titulo_limpo'][:75]} | {row['url']}")


def auditar_linhas_repetidas(df: pd.DataFrame, minimo_ocorrencias: int = 4) -> None:
    print(f"\n=== 2. LINHAS REPETIDAS POR FONTE (>= {minimo_ocorrencias} artigos) ===")
    encontrou_algo = False

    for id_fonte, grupo in df.groupby("id_fonte"):
        contador = Counter()
        exemplos_originais = {}

        for texto in grupo["texto_limpo"].astype(str):
            linhas_unicas = {
                re.sub(r"\s+", " ", linha).strip()
                for linha in texto.split("\n")
                if len(linha.strip()) >= 15
            }
            for linha in linhas_unicas:
                chave = linha.lower()
                contador[chave] += 1
                exemplos_originais.setdefault(chave, linha)

        repetidas = [
            (chave, qtd)
            for chave, qtd in contador.most_common(8)
            if qtd >= minimo_ocorrencias
        ]
        if repetidas:
            encontrou_algo = True
            print(f"\n  [{id_fonte}] ({len(grupo)} artigos):")
            for chave, qtd in repetidas:
                original = exemplos_originais[chave]
                recorte = original[:140] + ("..." if len(original) > 140 else "")
                print(f"    - {qtd:>3}x ({len(original):>3} chars): {recorte}")

    if not encontrou_algo:
        print("Nenhuma linha repetida frequente encontrada.")


def auditar_datas(df: pd.DataFrame) -> None:
    print("\n=== 3. DISTRIBUICAO TEMPORAL POR FONTE ===")
    print(
        f"{'Fonte':<16} | {'Grupo':<6} | {'SemData':<7} | {'Min':<10} | "
        f"{'Mediana':<10} | {'Max':<10} | {'Antes2026':<9} | {'AntesOut26'}"
    )
    print("-" * 96)

    corte_2026 = pd.Timestamp("2026-01-01", tz="UTC")
    corte_out26 = pd.Timestamp("2026-10-01", tz="UTC")

    for id_fonte, grupo in df.groupby("id_fonte"):
        grupo_div = grupo["grupo_divisao"].iloc[0]
        serie_str = grupo["data_publicacao"].astype(str).str.strip().replace("", pd.NA)
        datas = pd.to_datetime(serie_str, errors="coerce", format="mixed", utc=True)

        sem_data = int(datas.isna().sum())
        validas = datas.dropna()

        if validas.empty:
            print(
                f"{id_fonte:<16} | {grupo_div:<6} | {sem_data:<7} | {'-':<10} | "
                f"{'-':<10} | {'-':<10} | {0:<9} | {0}"
            )
            continue

        d_min = validas.min().strftime("%Y-%m-%d")
        d_med = validas.median().strftime("%Y-%m-%d")
        d_max = validas.max().strftime("%Y-%m-%d")
        antes_2026 = int((validas < corte_2026).sum())
        antes_out26 = int((validas < corte_out26).sum())

        print(
            f"{id_fonte:<16} | {grupo_div:<6} | {sem_data:<7} | {d_min:<10} | "
            f"{d_med:<10} | {d_max:<10} | {antes_2026:<9} | {antes_out26}"
        )


def auditar_termos_suspeitos(df: pd.DataFrame) -> None:
    print("\n=== 4. ARTIGOS COM TERMOS SUSPEITOS DO BASELINE 400 ===")
    linhas = []
    for id_fonte, grupo in df.groupby("id_fonte"):
        textos = grupo["texto_completo"].astype(str)
        contagem = {"id_fonte": id_fonte}
        for termo in TERMOS_SUSPEITOS:
            padrao = re.compile(rf"(?<!\w){re.escape(termo)}(?!\w)", re.IGNORECASE)
            contagem[termo] = int(textos.apply(lambda t: bool(padrao.search(t))).sum())
        linhas.append(contagem)

    tabela = pd.DataFrame(linhas).set_index("id_fonte")
    print(tabela.to_string())


def executar_auditoria() -> None:
    cfg = carregar_yaml(CAMINHO_TREINO)
    caminho_limpas = Path(cfg["dados"]["diretorio_intermediarios"]) / "noticias_limpas.parquet"
    if not caminho_limpas.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {caminho_limpas}")

    df = pd.read_parquet(caminho_limpas)
    print(f"Auditando {len(df)} artigos em {caminho_limpas}")

    auditar_idiomas(df)
    auditar_linhas_repetidas(df)
    auditar_datas(df)
    auditar_termos_suspeitos(df)


if __name__ == "__main__":
    executar_auditoria()