import json
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import yaml

from codigo.treinamento.modelo_duas_saidas import ModeloViesDuasSaidas


CAMINHO_TREINO = Path("configuracoes/treino.yaml")
COLUNA_TEXTO = "texto_completo"


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def fixar_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)


class ConjuntoNoticias(Dataset):
    def __init__(self, df: pd.DataFrame) -> None:
        self.textos = df[COLUNA_TEXTO].astype(str).tolist()
        self.direcoes = df["direcao_rotulo"].astype(np.float32).to_numpy()
        self.intensidades = df["intensidade_rotulo"].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.textos)

    def __getitem__(self, indice: int) -> dict:
        return {
            "texto": self.textos[indice],
            "direcao": self.direcoes[indice],
            "intensidade": self.intensidades[indice],
        }


def criar_funcao_lote(tokenizador, comprimento_maximo: int):
    def montar_lote(itens: list[dict]) -> dict:
        textos = [item["texto"] for item in itens]
        codificado = tokenizador(
            textos,
            padding=True,
            truncation=True,
            max_length=comprimento_maximo,
            return_tensors="pt",
        )
        codificado["direcao"] = torch.tensor(
            [item["direcao"] for item in itens], dtype=torch.float32
        )
        codificado["intensidade"] = torch.tensor(
            [item["intensidade"] for item in itens], dtype=torch.float32
        )
        return codificado

    return montar_lote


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


def criar_criterio_perda(nome_perda: str) -> nn.Module:
    if nome_perda.lower() == "huber":
        return nn.HuberLoss(delta=0.5)
    return nn.MSELoss()


@torch.no_grad()
def avaliar_modelo(
    modelo: nn.Module,
    carregador: DataLoader,
    criterio: nn.Module,
    dispositivo: torch.device,
    usar_fp16: bool,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    modelo.eval()
    perdas = []
    reais_dir, prevs_dir = [], []
    reais_int, prevs_int = [], []

    for lote in carregador:
        input_ids = lote["input_ids"].to(dispositivo)
        attention_mask = lote["attention_mask"].to(dispositivo)
        alvo_dir = lote["direcao"].to(dispositivo)
        alvo_int = lote["intensidade"].to(dispositivo)

        with torch.amp.autocast("cuda", enabled=usar_fp16):
            prev_dir, prev_int = modelo(input_ids=input_ids, attention_mask=attention_mask)
            perda = criterio(prev_dir, alvo_dir) + criterio(prev_int, alvo_int)

        perdas.append(float(perda.item()))
        reais_dir.append(alvo_dir.cpu().numpy())
        prevs_dir.append(prev_dir.float().cpu().numpy())
        reais_int.append(alvo_int.cpu().numpy())
        prevs_int.append(prev_int.float().cpu().numpy())

    return (
        float(np.mean(perdas)),
        np.concatenate(reais_dir),
        np.concatenate(prevs_dir),
        np.concatenate(reais_int),
        np.concatenate(prevs_int),
    )


def treinar_bertimbau() -> None:
    cfg = carregar_yaml(CAMINHO_TREINO)
    semente = int(cfg["projeto"]["semente_aleatoria"])
    fixar_semente(semente)

    usar_cuda = torch.cuda.is_available()
    dispositivo = torch.device("cuda" if usar_cuda else "cpu")
    usar_fp16 = bool(cfg["treinamento"]["precisao_mista_fp16"]) and usar_cuda

    nome_modelo = cfg["modelo"]["modelo_base"]
    comprimento_maximo = int(cfg["modelo"]["comprimento_maximo_tokens"])
    taxa_dropout = float(cfg["modelo"]["taxa_dropout"])

    tamanho_lote = int(cfg["treinamento"]["tamanho_lote"])
    passos_acumulacao = int(cfg["treinamento"]["passos_acumulacao_gradiente"])
    epocas = int(cfg["treinamento"]["epocas"])
    taxa_aprendizado = float(cfg["treinamento"]["taxa_aprendizado"])
    decaimento_peso = float(cfg["treinamento"]["decaimento_peso"])
    proporcao_aquecimento = float(cfg["treinamento"]["proporcao_aquecimento"])
    nome_perda = str(cfg["treinamento"]["funcao_perda"])

    dir_processados = Path(cfg["dados"]["diretorio_processados"])
    df_treino = pd.read_parquet(dir_processados / "treino.parquet")
    df_validacao = pd.read_parquet(dir_processados / "validacao.parquet")
    df_teste = pd.read_parquet(dir_processados / "teste.parquet")

    print(f"Dispositivo: {dispositivo} | FP16: {usar_fp16} | Modelo base: {nome_modelo}")
    if usar_cuda:
        torch.cuda.reset_peak_memory_stats()

    tokenizador = AutoTokenizer.from_pretrained(nome_modelo)
    funcao_lote = criar_funcao_lote(tokenizador, comprimento_maximo)

    loader_treino = DataLoader(
        ConjuntoNoticias(df_treino),
        batch_size=tamanho_lote,
        shuffle=True,
        num_workers=0,
        collate_fn=funcao_lote,
    )
    loader_validacao = DataLoader(
        ConjuntoNoticias(df_validacao),
        batch_size=tamanho_lote,
        shuffle=False,
        num_workers=0,
        collate_fn=funcao_lote,
    )
    loader_teste = DataLoader(
        ConjuntoNoticias(df_teste),
        batch_size=tamanho_lote,
        shuffle=False,
        num_workers=0,
        collate_fn=funcao_lote,
    )

    modelo = ModeloViesDuasSaidas(nome_modelo, taxa_dropout=taxa_dropout).to(dispositivo)
    criterio = criar_criterio_perda(nome_perda)
    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=taxa_aprendizado,
        weight_decay=decaimento_peso,
    )

    passos_por_epoca = math.ceil(len(loader_treino) / passos_acumulacao)
    total_passos = passos_por_epoca * epocas
    passos_aquecimento = int(total_passos * proporcao_aquecimento)
    agendador = get_linear_schedule_with_warmup(
        otimizador,
        num_warmup_steps=passos_aquecimento,
        num_training_steps=total_passos,
    )
    escalonador = torch.amp.GradScaler("cuda", enabled=usar_fp16)

    dir_modelo = Path("modelos/bertimbau_piloto")
    dir_modelo.mkdir(parents=True, exist_ok=True)
    caminho_pesos = dir_modelo / "melhor_modelo.pt"

    melhor_perda_val = float("inf")
    historico_epocas = []

    print(f"\nIniciando fine-tuning por {epocas} epocas ({len(df_treino)} artigos de treino)...\n")

    for epoca in range(1, epocas + 1):
        modelo.train()
        otimizador.zero_grad(set_to_none=True)
        perdas_treino = []

        barra = tqdm(loader_treino, desc=f"Epoca {epoca}/{epocas}", unit="lote")
        for passo, lote in enumerate(barra, start=1):
            input_ids = lote["input_ids"].to(dispositivo)
            attention_mask = lote["attention_mask"].to(dispositivo)
            alvo_dir = lote["direcao"].to(dispositivo)
            alvo_int = lote["intensidade"].to(dispositivo)

            with torch.amp.autocast("cuda", enabled=usar_fp16):
                prev_dir, prev_int = modelo(input_ids=input_ids, attention_mask=attention_mask)
                perda_bruta = criterio(prev_dir, alvo_dir) + criterio(prev_int, alvo_int)
                perda_norm = perda_bruta / passos_acumulacao

            escalonador.scale(perda_norm).backward()
            perdas_treino.append(float(perda_bruta.item()))

            if (passo % passos_acumulacao == 0) or (passo == len(loader_treino)):
                escalonador.unscale_(otimizador)
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
                escalonador.step(otimizador)
                escalonador.update()
                otimizador.zero_grad(set_to_none=True)
                agendador.step()

            barra.set_postfix(perda=f"{np.mean(perdas_treino):.4f}")

        perda_val, r_dir, p_dir, r_int, p_int = avaliar_modelo(
            modelo, loader_validacao, criterio, dispositivo, usar_fp16
        )
        met_dir_val = calcular_metricas(r_dir, p_dir)
        met_int_val = calcular_metricas(r_int, p_int)

        resumo_epoca = {
            "epoca": epoca,
            "perda_treino": round(float(np.mean(perdas_treino)), 4),
            "perda_validacao": round(perda_val, 4),
            "val_direcao": met_dir_val,
            "val_intensidade": met_int_val,
        }
        historico_epocas.append(resumo_epoca)

        marcador = ""
        if perda_val < melhor_perda_val:
            melhor_perda_val = perda_val
            torch.save(modelo.state_dict(), caminho_pesos)
            marcador = " [melhor]"

        print(
            f"  Epoca {epoca}: perda_treino={resumo_epoca['perda_treino']:.4f} | "
            f"perda_val={perda_val:.4f} | "
            f"val_dir_r={met_dir_val['correlacao_pearson']:+.3f} | "
            f"val_int_r={met_int_val['correlacao_pearson']:+.3f}{marcador}"
        )

    # Recarrega o melhor checkpoint para avaliacao final
    modelo.load_state_dict(torch.load(caminho_pesos, map_location=dispositivo, weights_only=True))

    _, r_dir_val, p_dir_val, r_int_val, p_int_val = avaliar_modelo(
        modelo, loader_validacao, criterio, dispositivo, usar_fp16
    )
    _, r_dir_tst, p_dir_tst, r_int_tst, p_int_tst = avaliar_modelo(
        modelo, loader_teste, criterio, dispositivo, usar_fp16
    )

    met_val = {
        "direcao": calcular_metricas(r_dir_val, p_dir_val),
        "intensidade": calcular_metricas(r_int_val, p_int_val),
    }
    met_tst = {
        "direcao": calcular_metricas(r_dir_tst, p_dir_tst),
        "intensidade": calcular_metricas(r_int_tst, p_int_tst),
    }

    pico_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if usar_cuda else 0.0
    )

    print(f"\nPico de VRAM utilizado na GPU: {pico_vram_mb} MB")
    print(f"\n{'Conjunto':<10} | {'Saida':<11} | {'MAE':<7} | {'RMSE':<7} | {'Correlacao (r)'}")
    print("-" * 62)
    for nome_conj, met in [("validacao", met_val), ("teste", met_tst)]:
        for saida in ("direcao", "intensidade"):
            m = met[saida]
            print(
                f"{nome_conj:<10} | {saida:<11} | {m['mae']:<7.4f} | "
                f"{m['rmse']:<7.4f} | {m['correlacao_pearson']:+.4f}"
            )

    df_avaliacao = df_teste.copy()
    df_avaliacao["prev_direcao"] = p_dir_tst
    df_avaliacao["prev_intensidade"] = p_int_tst

    teste_por_fonte = {}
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
        teste_por_fonte[id_fonte] = resumo_fonte
        print(
            f"{id_fonte:<15} | {resumo_fonte['direcao_real_media']:>+9.3f} | "
            f"{resumo_fonte['direcao_prevista_media']:>+9.3f} | "
            f"{resumo_fonte['intensidade_real_media']:>9.3f} | "
            f"{resumo_fonte['intensidade_prevista_media']:>9.3f}"
        )

    # Salva tokenizador e metadados junto ao checkpoint (pasta modelos/ ignorada no Git)
    tokenizador.save_pretrained(dir_modelo)
    metadados = {
        "modelo_base": nome_modelo,
        "comprimento_maximo_tokens": comprimento_maximo,
        "taxa_dropout": taxa_dropout,
        "coluna_texto": COLUNA_TEXTO,
        "restricoes_saida": {"direcao": "tanh [-1, 1]", "intensidade": "sigmoid [0, 1]"},
    }
    with (dir_modelo / "metadados.json").open("w", encoding="utf-8") as arquivo:
        json.dump(metadados, arquivo, ensure_ascii=False, indent=2)

    relatorio = {
        "modelo": "bertimbau_duas_saidas_piloto",
        "modelo_base": nome_modelo,
        "pico_vram_mb": pico_vram_mb,
        "historico_epocas": historico_epocas,
        "metricas": {"validacao": met_val, "teste": met_tst},
        "teste_por_fonte": teste_por_fonte,
    }
    caminho_relatorio = Path("relatorios/metricas_bertimbau_piloto.json")
    with caminho_relatorio.open("w", encoding="utf-8") as arquivo:
        json.dump(relatorio, arquivo, ensure_ascii=False, indent=2)

    print(f"\nCheckpoint salvo em: {caminho_pesos}")
    print(f"Relatorio salvo em: {caminho_relatorio}")


if __name__ == "__main__":
    treinar_bertimbau()