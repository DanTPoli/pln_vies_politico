from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
import yaml


CAMINHO_TREINO = Path("configuracoes/treino.yaml")
PROPORCAO_VALIDACAO = 0.20


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def preparar_conjuntos() -> None:
    cfg = carregar_yaml(CAMINHO_TREINO)
    semente = int(cfg["projeto"]["semente_aleatoria"])

    dir_intermediarios = Path(cfg["dados"]["diretorio_intermediarios"])
    dir_processados = Path(cfg["dados"]["diretorio_processados"])
    dir_processados.mkdir(parents=True, exist_ok=True)

    caminho_entrada = dir_intermediarios / "noticias_limpas.parquet"
    if not caminho_entrada.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {caminho_entrada}")

    df = pd.read_parquet(caminho_entrada)

    # Portais reservados para teste (Leave-Source-Out) nunca entram no treino/validacao
    df_teste = df[df["grupo_divisao"] == "teste"].copy().reset_index(drop=True)
    df_base_treino = df[df["grupo_divisao"] == "treino"].copy().reset_index(drop=True)

    # Divide 80/20 estratificado por portal para manter o balanceamento na validacao
    df_treino, df_validacao = train_test_split(
        df_base_treino,
        test_size=PROPORCAO_VALIDACAO,
        random_state=semente,
        stratify=df_base_treino["id_fonte"],
    )

    df_treino = df_treino.reset_index(drop=True)
    df_validacao = df_validacao.reset_index(drop=True)

    df_treino.to_parquet(dir_processados / "treino.parquet", index=False)
    df_validacao.to_parquet(dir_processados / "validacao.parquet", index=False)
    df_teste.to_parquet(dir_processados / "teste.parquet", index=False)

    print(f"Conjuntos salvos em: {dir_processados}\n")
    print(f"{'Conjunto':<12} | {'Artigos':<7} | {'Dir. Media':<10} | {'Int. Media':<10} | {'Fontes'}")
    print("-" * 82)
    for nome, parte in [
        ("treino", df_treino),
        ("validacao", df_validacao),
        ("teste", df_teste),
    ]:
        fontes_str = ", ".join(sorted(parte["id_fonte"].unique()))
        print(
            f"{nome:<12} | {len(parte):<7} | "
            f"{parte['direcao_rotulo'].mean():>+10.3f} | "
            f"{parte['intensidade_rotulo'].mean():>10.3f} | {fontes_str}"
        )

    print("\nDistribuicao detalhada por fonte:")
    tabela = pd.crosstab(
        df["id_fonte"],
        df["id_artigo"].map(
            {
                **{i: "1_treino" for i in df_treino["id_artigo"]},
                **{i: "2_validacao" for i in df_validacao["id_artigo"]},
                **{i: "3_teste" for i in df_teste["id_artigo"]},
            }
        ),
    )
    print(tabela.to_string())


if __name__ == "__main__":
    preparar_conjuntos()