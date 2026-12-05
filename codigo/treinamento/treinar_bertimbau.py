import argparse
import json
import math
import os
from pathlib import Path
import random

os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)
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
        # id_fonte e usado pelo balanceamento por fonte (WeightedRandomSampler).
        # Mantemos um fallback seguro: se a coluna nao existir no DataFrame,
        # expomos None para que o balanceamento possa ser desativado sem quebrar.
        if "id_fonte" in df.columns:
            self.ids_fonte = df["id_fonte"].astype(str).tolist()
        else:
            self.ids_fonte = None

    def __len__(self) -> int:
        return len(self.textos)

    @property
    def tem_id_fonte(self) -> bool:
        return self.ids_fonte is not None

    def __getitem__(self, indice: int) -> dict:
        return {
            "texto": self.textos[indice],
            "direcao": self.direcoes[indice],
            "intensidade": self.intensidades[indice],
        }


def tokenizar_inicio_fim(
    texto: str,
    tokenizador,
    comprimento_maximo: int,
    tokens_inicio: int,
    tokens_fim: int,
) -> list[int]:
    ids_conteudo = tokenizador.encode(texto, add_special_tokens=False)
    limite_conteudo = comprimento_maximo - 2

    if len(ids_conteudo) > limite_conteudo:
        n_inicio = min(tokens_inicio, limite_conteudo)
        n_fim = min(tokens_fim, limite_conteudo - n_inicio)
        parte_fim = ids_conteudo[-n_fim:] if n_fim > 0 else []
        ids_conteudo = ids_conteudo[:n_inicio] + parte_fim

    return [tokenizador.cls_token_id] + ids_conteudo + [tokenizador.sep_token_id]


def criar_funcao_lote(
    tokenizador,
    comprimento_maximo: int,
    tokens_inicio: int,
    tokens_fim: int,
):
    def montar_lote(itens: list[dict]) -> dict:
        lista_ids = [
            tokenizar_inicio_fim(
                item["texto"], tokenizador, comprimento_maximo, tokens_inicio, tokens_fim
            )
            for item in itens
        ]
        mascaras = [[1] * len(seq) for seq in lista_ids]
        codificado = tokenizador.pad(
            {"input_ids": lista_ids, "attention_mask": mascaras},
            padding=True,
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


def calcular_penalidade_vies_por_fonte(
    ids_fonte: np.ndarray,
    reais_dir: np.ndarray,
    prevs_dir: np.ndarray,
) -> float:
    # Penalidade de vies por fonte restrita a validacao (que vem SO das 6
    # fontes de treino). Para cada fonte calculamos o vies de direcao
    # (media_prev - media_real) e agregamos pela MEDIA dos valores absolutos.
    # Penalizar esse vies medio entre fontes combate a memorizacao do estilo
    # e da epoca das redacoes das 6 fontes de treino: preferimos epocas que
    # acertam a direcao de forma equilibrada entre as fontes, em vez de epocas
    # que apenas minimizam a perda agregada acertando mais em algumas fontes e
    # deslocando sistematicamente outras. Os arrays vem alinhados a ordem de
    # df_validacao (loader_validacao usa shuffle=False), entao ids_fonte pode
    # ser indexado diretamente pelas mesmas posicoes.
    ids_fonte = np.asarray(ids_fonte)
    vieses = []
    for fonte in np.unique(ids_fonte):
        mascara = ids_fonte == fonte
        if not np.any(mascara):
            continue
        vies_fonte = float(np.mean(prevs_dir[mascara]) - np.mean(reais_dir[mascara]))
        vieses.append(abs(vies_fonte))
    if not vieses:
        return 0.0
    return float(np.mean(vieses))


def criar_criterios(cfg_treino: dict) -> tuple[nn.Module, nn.Module, float]:
    nome_perda = str(cfg_treino.get("funcao_perda", "huber")).lower()
    peso_int = float(cfg_treino.get("peso_perda_intensidade", 2.0))
    if nome_perda == "huber":
        delta_dir = float(cfg_treino.get("delta_huber_direcao", 0.5))
        delta_int = float(cfg_treino.get("delta_huber_intensidade", 0.25))
        return nn.HuberLoss(delta=delta_dir), nn.HuberLoss(delta=delta_int), peso_int
    return nn.MSELoss(), nn.MSELoss(), peso_int


def montar_grupos_otimizador(
    modelo: ModeloViesDuasSaidas,
    lr_codificador: float,
    lr_cabecas: float,
    decaimento_peso: float,
) -> list[dict]:
    sem_decaimento = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grupos = {
        "cod_dec": [],
        "cod_sem": [],
        "cab_dec": [],
        "cab_sem": [],
    }
    for nome, param in modelo.named_parameters():
        if not param.requires_grad:
            continue
        eh_cabeca = nome.startswith(("cabeca_direcao", "cabeca_intensidade"))
        sem_dec = any(termo in nome for termo in sem_decaimento)
        chave = ("cab_" if eh_cabeca else "cod_") + ("sem" if sem_dec else "dec")
        grupos[chave].append(param)

    return [
        {"params": grupos["cod_dec"], "lr": lr_codificador, "weight_decay": decaimento_peso},
        {"params": grupos["cod_sem"], "lr": lr_codificador, "weight_decay": 0.0},
        {"params": grupos["cab_dec"], "lr": lr_cabecas, "weight_decay": decaimento_peso},
        {"params": grupos["cab_sem"], "lr": lr_cabecas, "weight_decay": 0.0},
    ]


@torch.no_grad()
def avaliar_modelo(
    modelo: nn.Module,
    carregador: DataLoader,
    criterio_dir: nn.Module,
    criterio_int: nn.Module,
    peso_int: float,
    dispositivo: torch.device,
    usar_fp16: bool,
    deslocamento_direcao: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # deslocamento_direcao e a media dos alvos de direcao do treino, usada na
    # centragem (centrar_alvo_direcao). Dentro da perda o alvo e deslocado para
    # o espaco centrado (alvo - deslocamento), pois o modelo aprende a prever
    # nesse espaco. Ja os arrays retornados (reais_dir/prevs_dir) sao trazidos
    # de volta a escala [-1, 1] original somando o deslocamento APOS o tanh do
    # modelo, garantindo que metricas e saidas fiquem na escala original.
    # Quando deslocamento_direcao == 0.0 o comportamento e identico ao antigo.
    modelo.eval()
    perdas = []
    reais_dir, prevs_dir = [], []
    reais_int, prevs_int = [], []

    for lote in carregador:
        input_ids = lote["input_ids"].to(dispositivo)
        attention_mask = lote["attention_mask"].to(dispositivo)
        alvo_dir = lote["direcao"].to(dispositivo)
        alvo_int = lote["intensidade"].to(dispositivo)
        # Alvo centrado usado apenas no calculo da perda.
        alvo_dir_centrado = alvo_dir - deslocamento_direcao

        with torch.amp.autocast("cuda", enabled=usar_fp16):
            prev_dir, prev_int = modelo(input_ids=input_ids, attention_mask=attention_mask)
            perda = criterio_dir(prev_dir, alvo_dir_centrado) + peso_int * criterio_int(
                prev_int, alvo_int
            )

        perdas.append(float(perda.item()))
        # Re-soma do deslocamento APOS o tanh: a nao linearidade atua no espaco
        # centrado e so depois trazemos a predicao de volta a escala original.
        reais_dir.append(alvo_dir.cpu().numpy())
        prevs_dir.append(prev_dir.float().cpu().numpy() + deslocamento_direcao)
        reais_int.append(alvo_int.cpu().numpy())
        prevs_int.append(prev_int.float().cpu().numpy())

    return (
        float(np.mean(perdas)),
        np.concatenate(reais_dir),
        np.concatenate(prevs_dir),
        np.concatenate(reais_int),
        np.concatenate(prevs_int),
    )


def treinar_bertimbau(experimento: str = "400") -> None:
    hf_logging.set_verbosity_error()
    cfg = carregar_yaml(CAMINHO_TREINO)
    semente = int(cfg["projeto"]["semente_aleatoria"])
    fixar_semente(semente)

    usar_cuda = torch.cuda.is_available()
    dispositivo = torch.device("cuda" if usar_cuda else "cpu")

    cfg_mod = cfg["modelo"]
    cfg_tr = cfg["treinamento"]
    usar_fp16 = bool(cfg_tr["precisao_mista_fp16"]) and usar_cuda

    nome_modelo = cfg_mod["modelo_base"]
    comprimento_maximo = int(cfg_mod["comprimento_maximo_tokens"])
    tokens_inicio = int(cfg_mod.get("tokens_inicio", 382))
    tokens_fim = int(cfg_mod.get("tokens_fim", 128))
    taxa_dropout = float(cfg_mod["taxa_dropout"])
    multi_sample_dropout = bool(cfg_mod.get("multi_sample_dropout", True))

    tamanho_lote = int(cfg_tr["tamanho_lote"])
    passos_acumulacao = int(cfg_tr["passos_acumulacao_gradiente"])
    epocas = int(cfg_tr["epocas"])
    paciencia = int(cfg_tr.get("paciencia_parada_antecipada", 2))
    lr_codificador = float(cfg_tr["taxa_aprendizado"])
    lr_cabecas = float(cfg_tr.get("taxa_aprendizado_cabecas", lr_codificador * 5))
    decaimento_peso = float(cfg_tr["decaimento_peso"])
    proporcao_aquecimento = float(cfg_tr["proporcao_aquecimento"])
    tipo_agendador = str(cfg_tr.get("agendador", "cosseno")).lower()
    # Novas chaves com defaults que preservam o comportamento antigo quando ausentes.
    balancear_por_fonte = bool(cfg_tr.get("balancear_por_fonte", False))
    centrar_alvo_direcao = bool(cfg_tr.get("centrar_alvo_direcao", False))
    # Selecao de epoca penalizando o vies medio por fonte na validacao.
    # Com defaults seguros, a flag ausente reproduz o comportamento antigo
    # (score de selecao = perda_validacao).
    selecao_epoca_penaliza_vies = bool(cfg_tr.get("selecao_epoca_penaliza_vies", False))
    peso_penalidade_vies = float(cfg_tr.get("peso_penalidade_vies_fonte", 1.0))

    dir_processados = Path(cfg["dados"]["diretorio_processados"])
    df_treino = pd.read_parquet(dir_processados / "treino.parquet")
    df_validacao = pd.read_parquet(dir_processados / "validacao.parquet")
    df_teste = pd.read_parquet(dir_processados / "teste.parquet")

    print(
        f"Experimento: {experimento} | Dispositivo: {dispositivo} | FP16: {usar_fp16}\n"
        f"Modelo base: {nome_modelo} | Truncamento: inicio({tokens_inicio}) + fim({tokens_fim})\n"
        f"Lote efetivo: {tamanho_lote * passos_acumulacao} | "
        f"LR codificador/cabecas: {lr_codificador:.1e} / {lr_cabecas:.1e}"
    )
    if usar_cuda:
        torch.cuda.reset_peak_memory_stats()

    tokenizador = AutoTokenizer.from_pretrained(nome_modelo)
    funcao_lote = criar_funcao_lote(
        tokenizador, comprimento_maximo, tokens_inicio, tokens_fim
    )

    # Centragem do alvo de direcao: deslocamento = media dos rotulos de direcao
    # do treino. Quando desativada (ou chave ausente), deslocamento = 0.0 e o
    # comportamento e identico ao antigo. Como a FEAT-002 ja zerou a media dos
    # rotulos de treino, o deslocamento tende a ~0, mas a mecanica fica correta
    # para qualquer distribuicao de rotulos.
    deslocamento_direcao = 0.0
    if centrar_alvo_direcao:
        deslocamento_direcao = float(df_treino["direcao_rotulo"].astype(np.float32).mean())
        print(
            f"Centragem do alvo de direcao ativada | deslocamento = {deslocamento_direcao:+.4f}"
        )

    conjunto_treino = ConjuntoNoticias(df_treino)

    # Balanceamento por fonte: WeightedRandomSampler com peso por amostra =
    # 1/contagem_da_fonte. Sampler e shuffle sao mutuamente exclusivos, entao
    # quando o sampler e usado o shuffle e desativado. Fallback seguro: se a
    # coluna id_fonte faltar, avisamos e caimos para shuffle=True.
    amostrador_treino = None
    usar_shuffle_treino = True
    if balancear_por_fonte:
        if conjunto_treino.tem_id_fonte:
            ids_fonte_treino = conjunto_treino.ids_fonte
            contagem_por_fonte: dict[str, int] = {}
            for id_fonte in ids_fonte_treino:
                contagem_por_fonte[id_fonte] = contagem_por_fonte.get(id_fonte, 0) + 1
            pesos_amostra = [
                1.0 / contagem_por_fonte[id_fonte] for id_fonte in ids_fonte_treino
            ]
            amostrador_treino = WeightedRandomSampler(
                weights=torch.as_tensor(pesos_amostra, dtype=torch.double),
                num_samples=len(pesos_amostra),
                replacement=True,
            )
            usar_shuffle_treino = False
            print(
                "Balanceamento por fonte ativado | "
                f"{len(contagem_por_fonte)} fontes de treino equalizadas via WeightedRandomSampler"
            )
        else:
            print(
                "AVISO: 'balancear_por_fonte' ativo, mas a coluna 'id_fonte' nao existe no "
                "conjunto de treino. Balanceamento desativado; usando shuffle=True."
            )

    loader_treino = DataLoader(
        conjunto_treino,
        batch_size=tamanho_lote,
        shuffle=usar_shuffle_treino,
        sampler=amostrador_treino,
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

    modelo = ModeloViesDuasSaidas(
        nome_modelo,
        taxa_dropout=taxa_dropout,
        multi_sample_dropout=multi_sample_dropout,
    ).to(dispositivo)

    criterio_dir, criterio_int, peso_int = criar_criterios(cfg_tr)
    grupos_otim = montar_grupos_otimizador(
        modelo, lr_codificador, lr_cabecas, decaimento_peso
    )
    otimizador = torch.optim.AdamW(grupos_otim)

    passos_por_epoca = math.ceil(len(loader_treino) / passos_acumulacao)
    total_passos = passos_por_epoca * epocas
    passos_aquecimento = int(total_passos * proporcao_aquecimento)

    if tipo_agendador == "cosseno":
        agendador = get_cosine_schedule_with_warmup(
            otimizador,
            num_warmup_steps=passos_aquecimento,
            num_training_steps=total_passos,
        )
    else:
        agendador = get_linear_schedule_with_warmup(
            otimizador,
            num_warmup_steps=passos_aquecimento,
            num_training_steps=total_passos,
        )
    escalonador = torch.amp.GradScaler("cuda", enabled=usar_fp16)

    dir_modelo = Path(f"modelos/bertimbau_{experimento}")
    dir_modelo.mkdir(parents=True, exist_ok=True)
    caminho_pesos = dir_modelo / "melhor_modelo.pt"

    # Score de selecao do melhor checkpoint. Quando a penalizacao de vies por
    # fonte esta desativada, o score e identico a perda_validacao, reproduzindo
    # exatamente o comportamento antigo (menor perda_validacao). Quando ativa,
    # o score passa a somar a penalidade ponderada (ver uso no laco de epocas).
    melhor_score_selecao = float("inf")
    epocas_sem_melhora = 0
    historico_epocas = []

    # id_fonte da validacao alinhado a ordem dos arrays retornados por
    # avaliar_modelo (loader_validacao usa shuffle=False, logo mesma ordem de
    # df_validacao). Usado apenas quando a penalizacao de vies esta ativa.
    # Fallback seguro: sem a coluna id_fonte nao ha como agrupar por fonte,
    # entao a penalidade fica neutra (0.0) e o score cai para perda_validacao.
    if "id_fonte" in df_validacao.columns:
        ids_fonte_validacao = df_validacao["id_fonte"].astype(str).to_numpy()
    else:
        ids_fonte_validacao = None
        if selecao_epoca_penaliza_vies:
            print(
                "AVISO: 'selecao_epoca_penaliza_vies' ativo, mas a coluna 'id_fonte' nao "
                "existe na validacao. Penalidade de vies desativada; score = perda_validacao."
            )

    if selecao_epoca_penaliza_vies:
        print(
            "Selecao de epoca penalizando vies por fonte ativada | "
            f"peso = {peso_penalidade_vies:.3f}"
        )

    print(
        f"\nIniciando fine-tuning por ate {epocas} epocas "
        f"({len(df_treino)} treino | {len(df_validacao)} validacao | {len(df_teste)} teste)...\n"
    )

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
            # Alvo de direcao centrado para a perda (subtrai o deslocamento).
            # Quando a centragem esta desativada, deslocamento_direcao == 0.0.
            alvo_dir_centrado = alvo_dir - deslocamento_direcao

            with torch.amp.autocast("cuda", enabled=usar_fp16):
                prev_dir, prev_int = modelo(input_ids=input_ids, attention_mask=attention_mask)
                perda_bruta = criterio_dir(prev_dir, alvo_dir_centrado) + peso_int * criterio_int(
                    prev_int, alvo_int
                )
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
            modelo,
            loader_validacao,
            criterio_dir,
            criterio_int,
            peso_int,
            dispositivo,
            usar_fp16,
            deslocamento_direcao,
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

        # Score de selecao da epoca. Com a flag desativada (ou sem id_fonte na
        # validacao) a penalidade e 0.0 e score_selecao == perda_val, logo a
        # escolha do melhor checkpoint e o early stopping sao identicos ao
        # comportamento antigo. Com a flag ativa, somamos a penalidade de vies
        # medio por fonte (so da validacao, nunca do teste) ponderada pelo peso
        # configurado. A penalidade usa EXCLUSIVAMENTE os arrays de validacao
        # (r_dir/p_dir), alinhados a df_validacao; df_teste/loader_teste NUNCA
        # participam da selecao de epoca.
        penalidade_vies = 0.0
        if selecao_epoca_penaliza_vies and ids_fonte_validacao is not None:
            penalidade_vies = calcular_penalidade_vies_por_fonte(
                ids_fonte_validacao, r_dir, p_dir
            )
        score_selecao = perda_val + peso_penalidade_vies * penalidade_vies

        marcador = ""
        if score_selecao < melhor_score_selecao:
            melhor_score_selecao = score_selecao
            epocas_sem_melhora = 0
            torch.save(modelo.state_dict(), caminho_pesos)
            marcador = " [melhor]"
        else:
            epocas_sem_melhora += 1

        linha_log = (
            f"  Epoca {epoca}: perda_treino={resumo_epoca['perda_treino']:.4f} | "
            f"perda_val={perda_val:.4f} | "
            f"val_dir_r={met_dir_val['correlacao_pearson']:+.3f} | "
            f"val_int_r={met_int_val['correlacao_pearson']:+.3f}"
        )
        # So estendemos o log com penalidade/score quando a flag esta ativa,
        # preservando o formato existente dos prints no comportamento antigo.
        if selecao_epoca_penaliza_vies:
            linha_log += (
                f" | pen_vies={penalidade_vies:.4f} | score={score_selecao:.4f}"
            )
        print(linha_log + marcador)

        if epocas_sem_melhora >= paciencia:
            print(f"  Parada antecipada acionada apos {paciencia} epocas sem melhora na validacao.")
            break

    modelo.load_state_dict(torch.load(caminho_pesos, map_location=dispositivo, weights_only=True))

    _, r_dir_val, p_dir_val, r_int_val, p_int_val = avaliar_modelo(
        modelo,
        loader_validacao,
        criterio_dir,
        criterio_int,
        peso_int,
        dispositivo,
        usar_fp16,
        deslocamento_direcao,
    )
    _, r_dir_tst, p_dir_tst, r_int_tst, p_int_tst = avaliar_modelo(
        modelo,
        loader_teste,
        criterio_dir,
        criterio_int,
        peso_int,
        dispositivo,
        usar_fp16,
        deslocamento_direcao,
    )

    met_val = {
        "direcao": calcular_metricas(r_dir_val, p_dir_val),
        "intensidade": calcular_metricas(r_int_val, p_int_val),
    }
    met_tst = {
        "direcao": calcular_metricas(r_dir_tst, p_dir_tst),
        "intensidade": calcular_metricas(r_int_tst, p_int_tst),
    }

    # Vies de predicao de direcao: quantifica o deslocamento sistemico das
    # predicoes em relacao aos alvos (media_prev - media_real). Reaproveita os
    # arrays ja calculados (sem re-inferencia); valores positivos indicam
    # deslocamento a direita e negativos deslocamento a esquerda.
    def _resumo_vies(reais: np.ndarray, previstos: np.ndarray) -> dict:
        media_prev = float(np.mean(previstos))
        media_real = float(np.mean(reais))
        return {
            "media_prev": round(media_prev, 4),
            "media_real": round(media_real, 4),
            "vies_medio": round(media_prev - media_real, 4),
        }

    vies_predicao = {
        "validacao": _resumo_vies(r_dir_val, p_dir_val),
        "teste": _resumo_vies(r_dir_tst, p_dir_tst),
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

    print("\nVies de predicao de direcao (media_prev - media_real):")
    print(f"{'Conjunto':<10} | {'Media prev':<11} | {'Media real':<11} | {'Vies medio'}")
    print("-" * 52)
    for nome_conj in ("validacao", "teste"):
        vp = vies_predicao[nome_conj]
        print(
            f"{nome_conj:<10} | {vp['media_prev']:>+11.4f} | "
            f"{vp['media_real']:>+11.4f} | {vp['vies_medio']:>+.4f}"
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

    tokenizador.save_pretrained(dir_modelo)
    metadados = {
        "experimento": experimento,
        "modelo_base": nome_modelo,
        "comprimento_maximo_tokens": comprimento_maximo,
        "tokens_inicio": tokens_inicio,
        "tokens_fim": tokens_fim,
        "taxa_dropout": taxa_dropout,
        "multi_sample_dropout": multi_sample_dropout,
        "coluna_texto": COLUNA_TEXTO,
        "restricoes_saida": {"direcao": "tanh [-1, 1]", "intensidade": "sigmoid [0, 1]"},
        # Persistimos o deslocamento da centragem (media dos alvos de direcao do
        # treino, ou 0.0 quando centrar_alvo_direcao=False) para a inferencia poder
        # re-somar o mesmo valor apos o tanh. Reutiliza a variavel ja calculada.
        "deslocamento_direcao": float(deslocamento_direcao),
        "balancear_por_fonte": bool(balancear_por_fonte),
        "centrar_alvo_direcao": bool(centrar_alvo_direcao),
    }
    with (dir_modelo / "metadados.json").open("w", encoding="utf-8") as arquivo:
        json.dump(metadados, arquivo, ensure_ascii=False, indent=2)

    relatorio = {
        "modelo": f"bertimbau_duas_saidas_{experimento}",
        "experimento": experimento,
        "modelo_base": nome_modelo,
        "artigos": {
            "treino": int(len(df_treino)),
            "validacao": int(len(df_validacao)),
            "teste": int(len(df_teste)),
        },
        "pico_vram_mb": pico_vram_mb,
        "historico_epocas": historico_epocas,
        "metricas": {"validacao": met_val, "teste": met_tst},
        "vies_predicao": vies_predicao,
        "teste_por_fonte": teste_por_fonte,
    }
    caminho_relatorio = Path(f"relatorios/metricas_bertimbau_{experimento}.json")
    with caminho_relatorio.open("w", encoding="utf-8") as arquivo:
        json.dump(relatorio, arquivo, ensure_ascii=False, indent=2)

    print(f"\nCheckpoint salvo em: {caminho_pesos}")
    print(f"Relatorio salvo em: {caminho_relatorio}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning do BERTimbau com duas saidas.")
    parser.add_argument(
        "--experimento",
        type=str,
        default="400",
        help="Nome/sufixo do experimento para versionar checkpoint e relatorio (ex.: 400).",
    )
    args = parser.parse_args()
    treinar_bertimbau(experimento=args.experimento)