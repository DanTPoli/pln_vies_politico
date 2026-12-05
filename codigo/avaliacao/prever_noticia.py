import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from transformers import AutoTokenizer, logging as hf_logging
import yaml

from codigo.ingestao.coletar_noticias import extrair_noticia
from codigo.preprocessamento.limpar_noticias import (
    compilar_regex_termos,
    mascarar_texto,
    normalizar_unicode_e_espacos,
)
from codigo.treinamento.modelo_duas_saidas import ModeloViesDuasSaidas
from codigo.treinamento.treinar_bertimbau import tokenizar_inicio_fim


CAMINHO_FONTES = Path("configuracoes/fontes.yaml")
DIRETORIO_MODELO_PADRAO = Path("modelos/bertimbau_400")


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def carregar_padroes_mascara_globais(cfg_fontes: dict) -> list:
    todos_termos = []
    for fonte in cfg_fontes.get("fontes", []):
        todos_termos.extend(fonte.get("termos_mascarados", []))
    return compilar_regex_termos(todos_termos)


def rotular_direcao(valor: float) -> str:
    if valor <= -0.50:
        return "Esquerda"
    if valor <= -0.15:
        return "Centro-Esquerda"
    if valor < 0.15:
        return "Centro / Neutro"
    if valor < 0.50:
        return "Centro-Direita"
    return "Direita"


def rotular_intensidade(valor: float) -> str:
    if valor < 0.35:
        return "Baixa (perfil factual)"
    if valor < 0.65:
        return "Moderada"
    return "Alta (perfil opinativo/ideologico)"


def barra_escala(valor: float, minimo: float, maximo: float, largura: int = 20) -> str:
    proporcao = max(0.0, min(1.0, (valor - minimo) / (maximo - minimo)))
    posicao = int(round(proporcao * largura))
    tracos = ["-"] * (largura + 1)
    if minimo < 0 < maximo:
        tracos[largura // 2] = "|"
    tracos[posicao] = "O"
    return "[" + "".join(tracos) + "]"


class PreditorVies:
    def __init__(self, diretorio_modelo: Path) -> None:
        hf_logging.set_verbosity_error()

        caminho_pesos = diretorio_modelo / "melhor_modelo.pt"
        caminho_meta = diretorio_modelo / "metadados.json"

        if not caminho_pesos.exists() or not caminho_meta.exists():
            raise FileNotFoundError(
                f"Checkpoint nao encontrado em {diretorio_modelo}. "
                "Execute o treinamento antes da inferencia."
            )

        with caminho_meta.open("r", encoding="utf-8") as arquivo:
            self.metadados = json.load(arquivo)

        self.diretorio_modelo = diretorio_modelo
        self.experimento = str(self.metadados.get("experimento", diretorio_modelo.name))
        self.cfg_fontes = carregar_yaml(CAMINHO_FONTES)
        self.padroes_mascara = carregar_padroes_mascara_globais(self.cfg_fontes)
        self.cabecalhos = {"User-Agent": self.cfg_fontes["coleta"]["agente_usuario"]}
        self.tempo_limite = int(self.cfg_fontes["coleta"]["tempo_limite_segundos"])

        self.usar_cuda = torch.cuda.is_available()
        self.dispositivo = torch.device("cuda" if self.usar_cuda else "cpu")
        self.comprimento_maximo = int(self.metadados["comprimento_maximo_tokens"])
        self.tokens_inicio = self.metadados.get("tokens_inicio")
        self.tokens_fim = self.metadados.get("tokens_fim")
        # Deslocamento da centragem usado no treino; fallback 0.0 mantem
        # compatibilidade com checkpoints antigos que nao gravavam a chave.
        self.deslocamento_direcao = float(self.metadados.get("deslocamento_direcao", 0.0))
        self.usa_inicio_fim = (
            self.tokens_inicio is not None and self.tokens_fim is not None
        )

        modo_trunc = (
            f"inicio({self.tokens_inicio}) + fim({self.tokens_fim})"
            if self.usa_inicio_fim
            else f"simples ({self.comprimento_maximo} tokens)"
        )
        print(
            f"Carregando checkpoint '{self.experimento}' ({diretorio_modelo}) "
            f"em {self.dispositivo} | Truncamento: {modo_trunc}..."
        )

        self.tokenizador = AutoTokenizer.from_pretrained(diretorio_modelo)
        self.modelo = ModeloViesDuasSaidas(
            nome_modelo_base=self.metadados["modelo_base"],
            taxa_dropout=float(self.metadados["taxa_dropout"]),
            multi_sample_dropout=bool(self.metadados.get("multi_sample_dropout", False)),
        ).to(self.dispositivo)
        self.modelo.load_state_dict(
            torch.load(caminho_pesos, map_location=self.dispositivo, weights_only=True)
        )
        self.modelo.eval()
        print("Modelo pronto para inferencia.\n")

    @torch.no_grad()
    def prever_texto(self, texto_completo: str) -> tuple[float, float, int, int]:
        total_tokens_brutos = (
            len(self.tokenizador.encode(texto_completo, add_special_tokens=False)) + 2
        )

        if self.usa_inicio_fim:
            ids = tokenizar_inicio_fim(
                texto=texto_completo,
                tokenizador=self.tokenizador,
                comprimento_maximo=self.comprimento_maximo,
                tokens_inicio=int(self.tokens_inicio),
                tokens_fim=int(self.tokens_fim),
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.dispositivo)
            attention_mask = torch.ones_like(input_ids, device=self.dispositivo)
        else:
            codificado = self.tokenizador(
                texto_completo,
                padding=True,
                truncation=True,
                max_length=self.comprimento_maximo,
                return_tensors="pt",
            )
            input_ids = codificado["input_ids"].to(self.dispositivo)
            attention_mask = codificado["attention_mask"].to(self.dispositivo)

        tokens_usados = int(attention_mask.sum().item())

        with torch.amp.autocast("cuda", enabled=self.usar_cuda):
            dir_tensor, int_tensor = self.modelo(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        # Re-somamos o deslocamento da centragem apos o tanh (que o modelo
        # aprendeu a prever no espaco centrado) e aplicamos clip em [-1, 1],
        # pois o tanh garante essa faixa so antes da re-soma.
        direcao = max(-1.0, min(1.0, float(dir_tensor.item()) + self.deslocamento_direcao))

        return (
            direcao,
            float(int_tensor.item()),
            tokens_usados,
            total_tokens_brutos,
        )

    def analisar_url(self, url: str) -> None:
        url = url.strip().strip('"').strip("'")
        if not url.startswith(("http://", "https://")):
            print("URL invalida. Informe um link completo com http:// ou https://.\n")
            return

        print(f"\nBaixando e extraindo: {url}")
        dados, motivo = extrair_noticia(url, self.cabecalhos, self.tempo_limite)
        if not dados or not dados.get("text"):
            print(f"Nao foi possivel extrair a noticia (motivo: {motivo}).\n")
            return

        autor = (dados.get("author") or "").strip()
        titulo_norm = normalizar_unicode_e_espacos(dados.get("title") or "")
        texto_norm = normalizar_unicode_e_espacos(dados.get("text") or "")

        titulo_limpo, m_tit = mascarar_texto(titulo_norm, self.padroes_mascara, autor)
        texto_limpo, m_txt = mascarar_texto(texto_norm, self.padroes_mascara, autor)
        texto_completo = f"{titulo_limpo}\n\n{texto_limpo}" if titulo_limpo else texto_limpo

        qtd_palavras = len(texto_limpo.split())
        if qtd_palavras == 0:
            print("O texto ficou vazio apos a limpeza.\n")
            return

        direcao, intensidade, tokens_usados, total_tokens = self.prever_texto(
            texto_completo
        )
        dominio = urlparse(url).netloc.removeprefix("www.")

        if total_tokens > self.comprimento_maximo:
            if self.usa_inicio_fim:
                aviso_trunc = (
                    f" (truncado de {total_tokens}: "
                    f"{self.tokens_inicio} inicio + {self.tokens_fim} fim)"
                )
            else:
                aviso_trunc = (
                    f" (truncado de {total_tokens}: primeiros {self.comprimento_maximo})"
                )
        else:
            aviso_trunc = ""

        print("-" * 76)
        print(f"Modelo     : {self.experimento} ({self.diretorio_modelo})")
        print(f"Dominio    : {dominio}")
        print(f"Titulo     : {titulo_norm or '(sem titulo)'}")
        print(f"Data       : {dados.get('date') or '(nao informada)'}")
        print(f"Volume     : {qtd_palavras} palavras | {tokens_usados} tokens{aviso_trunc}")
        print(f"Mascaras   : {m_tit + m_txt} mencao(oes) a portais substituidas por [PORTAL]")
        print("-" * 76)
        print(
            f"Direcao    : {direcao:+.3f}  Esq {barra_escala(direcao, -1.0, 1.0)} Dir  "
            f"-> {rotular_direcao(direcao)}"
        )
        print(
            f"Intensidade: {intensidade:.3f}  Fac {barra_escala(intensidade, 0.0, 1.0)} Opi  "
            f"-> {rotular_intensidade(intensidade)}"
        )
        print("-" * 76 + "\n")


def executar_inferencia(url: str | None, diretorio_modelo: Path) -> None:
    preditor = PreditorVies(diretorio_modelo)

    if url:
        preditor.analisar_url(url)
        return

    print("Modo interativo — cole links de noticias ou digite 'sair' para encerrar.")
    while True:
        try:
            entrada = input("URL da noticia > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrado.")
            break

        if not entrada:
            continue
        if entrada.lower() in {"sair", "exit", "q"}:
            print("Encerrado.")
            break

        preditor.analisar_url(entrada)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Estima direcao e intensidade politica a partir da URL de uma noticia."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Link direto da noticia (se omitido, abre modo interativo no terminal).",
    )
    parser.add_argument(
        "--modelo",
        type=Path,
        default=DIRETORIO_MODELO_PADRAO,
        help=f"Pasta do checkpoint treinado (padrao: {DIRETORIO_MODELO_PADRAO}).",
    )
    args = parser.parse_args()
    executar_inferencia(url=args.url, diretorio_modelo=args.modelo)