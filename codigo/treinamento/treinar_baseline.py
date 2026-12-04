import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import yaml


CAMINHO_TREINO = Path("configuracoes/treino.yaml")
COLUNA_TEXTO = "texto_completo"


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def calcular_metricas(y_real: np.ndarray, y_previsto: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_real, y_previsto))
    rmse = float(root_mean_squared_error(y_real, y_previsto))
    if np.std(y_real) == 0 or np.std(y_previsto) == 0:
        correlacao = 0.0
    else:
        correlacao = float(np.corrcoef(y_real, y_previsto)[0, 1])
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "correlacao_pearson": round(correlacao, 4),
    }


def extrair_termos_extremos(
    vetorizador: TfidfVectorizer,
    modelo: Ridge,
    top_n: int = 12,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    termos = np.array(vetorizador.get_feature_names_out())
    pesos = modelo.coef_

    indices_neg = np.argsort(pesos)[:top_n]
    indices_pos = np.argsort(pesos)[-top_n:][::-1]

    mais_negativos = [(str(termos[i]), round(float(pesos[i]), 3)) for i in indices_neg]
    mais_positivos = [(str(termos[i]), round(float(pesos[i]), 3)) for i in indices_pos]
    return mais_negativos, mais_positivos


def treinar_baseline(experimento: str | None = None) -> None:
    cfg = carregar_yaml(CAMINHO_TREINO)
    semente = int(cfg["projeto"]["semente_aleatoria"])
    dir_processados = Path(cfg["dados"]["diretorio_processados"])

    df_treino = pd.read_parquet(dir_processados / "treino.parquet")
    df_validacao = pd.read_parquet(dir_processados / "validacao.parquet")
    df_teste = pd.read_parquet(dir_processados / "teste.parquet")

    vetorizador = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.90,
        sublinear_tf=True,
        stop_words=["portal", "autor"],
        token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
    )

    x_treino = vetorizador.fit_transform(df_treino[COLUNA_TEXTO])
    x_validacao = vetorizador.transform(df_validacao[COLUNA_TEXTO])
    x_teste = vetorizador.transform(df_teste[COLUNA_TEXTO])

    modelo_direcao = Ridge(alpha=1.0, random_state=semente)
    modelo_intensidade = Ridge(alpha=1.0, random_state=semente)

    modelo_direcao.fit(x_treino, df_treino["direcao_rotulo"].to_numpy())
    modelo_intensidade.fit(x_treino, df_treino["intensidade_rotulo"].to_numpy())

    sufixo = f"_{experimento}" if experimento else ""
    relatorio = {
        "modelo": f"baseline_tfidf_ridge{sufixo}",
        "experimento": experimento or "padrao",
        "coluna_texto": COLUNA_TEXTO,
        "artigos": {
            "treino": int(len(df_treino)),
            "validacao": int(len(df_validacao)),
            "teste": int(len(df_teste)),
        },
        "vocabulario_termos": int(len(vetorizador.get_feature_names_out())),
        "metricas": {},
        "teste_por_fonte": {},
    }

    print(
        f"Experimento: {relatorio['experimento']} | "
        f"Vocabulario TF-IDF: {relatorio['vocabulario_termos']} termos (1-2 gramas)\n"
    )
    print(
        f"{'Conjunto':<10} | {'Saida':<11} | {'MAE':<7} | {'RMSE':<7} | {'Correlacao (r)'}"
    )
    print("-" * 62)

    for nome_conj, x_mat, df_conj in [
        ("validacao", x_validacao, df_validacao),
        ("teste", x_teste, df_teste),
    ]:
        prev_dir = np.clip(modelo_direcao.predict(x_mat), -1.0, 1.0)
        prev_int = np.clip(modelo_intensidade.predict(x_mat), 0.0, 1.0)

        met_dir = calcular_metricas(df_conj["direcao_rotulo"].to_numpy(), prev_dir)
        met_int = calcular_metricas(df_conj["intensidade_rotulo"].to_numpy(), prev_int)

        relatorio["metricas"][nome_conj] = {
            "direcao": met_dir,
            "intensidade": met_int,
        }

        print(
            f"{nome_conj:<10} | {'direcao':<11} | {met_dir['mae']:<7.4f} | "
            f"{met_dir['rmse']:<7.4f} | {met_dir['correlacao_pearson']:+.4f}"
        )
        print(
            f"{nome_conj:<10} | {'intensidade':<11} | {met_int['mae']:<7.4f} | "
            f"{met_int['rmse']:<7.4f} | {met_int['correlacao_pearson']:+.4f}"
        )

        if nome_conj == "teste":
            df_avaliacao = df_conj.copy()
            df_avaliacao["prev_direcao"] = prev_dir
            df_avaliacao["prev_intensidade"] = prev_int

            print("\nDesempenho nos portais ineditos (Leave-Source-Out):")
            print(
                f"{'Fonte (teste)':<15} | {'Dir. Real':<9} | {'Dir. Prev':<9} | "
                f"{'Int. Real':<9} | {'Int. Prev'}"
            )
            print("-" * 64)
            for id_fonte, grupo in df_avaliacao.groupby("id_fonte"):
                resumo_fonte = {
                    "direcao_real_media": round(float(grupo["direcao_rotulo"].mean()), 3),
                    "direcao_prevista_media": round(float(grupo["prev_direcao"].mean()), 3),
                    "intensidade_real_media": round(float(grupo["intensidade_rotulo"].mean()), 3),
                    "intensidade_prevista_media": round(float(grupo["prev_intensidade"].mean()), 3),
                }
                relatorio["teste_por_fonte"][id_fonte] = resumo_fonte
                print(
                    f"{id_fonte:<15} | {resumo_fonte['direcao_real_media']:>+9.3f} | "
                    f"{resumo_fonte['direcao_prevista_media']:>+9.3f} | "
                    f"{resumo_fonte['intensidade_real_media']:>9.3f} | "
                    f"{resumo_fonte['intensidade_prevista_media']:>9.3f}"
                )

    esq, dir_ = extrair_termos_extremos(vetorizador, modelo_direcao, top_n=12)
    factual, opinativo = extrair_termos_extremos(vetorizador, modelo_intensidade, top_n=10)

    relatorio["auditoria_termos"] = {
        "puxam_esquerda": esq,
        "puxam_direita": dir_,
        "puxam_factual": factual,
        "puxam_opinativo": opinativo,
    }

    print("\n=== AUDITORIA DE TERMOS (verifique se ha vazamento de portal) ===")
    print("Mais puxam para ESQUERDA  :", ", ".join(f"{t} ({p:+.2f})" for t, p in esq))
    print("Mais puxam para DIREITA   :", ", ".join(f"{t} ({p:+.2f})" for t, p in dir_))
    print("Mais puxam para FACTUAL   :", ", ".join(f"{t} ({p:+.2f})" for t, p in factual))
    print("Mais puxam para OPINATIVO :", ", ".join(f"{t} ({p:+.2f})" for t, p in opinativo))

    dir_modelo = Path(f"modelos/baseline_tfidf{sufixo}")
    dir_modelo.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vetorizador": vetorizador,
            "modelo_direcao": modelo_direcao,
            "modelo_intensidade": modelo_intensidade,
        },
        dir_modelo / "baseline.joblib",
    )

    caminho_relatorio = Path(f"relatorios/metricas_baseline{sufixo}.json")
    caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
    with caminho_relatorio.open("w", encoding="utf-8") as arquivo:
        json.dump(relatorio, arquivo, ensure_ascii=False, indent=2)

    print(f"\nModelo salvo em: {dir_modelo / 'baseline.joblib'}")
    print(f"Relatorio salvo em: {caminho_relatorio}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelo baseline TF-IDF + Ridge.")
    parser.add_argument(
        "--experimento",
        type=str,
        default=None,
        help="Sufixo opcional para versionar modelo e relatorio (ex.: 400).",
    )
    args = parser.parse_args()
    treinar_baseline(experimento=args.experimento)