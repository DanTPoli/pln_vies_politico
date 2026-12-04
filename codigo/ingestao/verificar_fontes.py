from pathlib import Path
import time

import feedparser
import requests
import trafilatura
import yaml


CAMINHO_FONTES = Path("configuracoes/fontes.yaml")
CAMINHO_TREINO = Path("configuracoes/treino.yaml")


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def testar_artigo(url: str, cabecalhos: dict, tempo_limite: int) -> tuple[int, str]:
    try:
        resposta = requests.get(url, headers=cabecalhos, timeout=tempo_limite)
        if resposta.status_code != 200:
            return 0, f"HTTP {resposta.status_code}"

        texto = trafilatura.extract(
            resposta.text,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
        )
        if not texto:
            return 0, "texto vazio"

        palavras = len(texto.split())
        return palavras, "ok"
    except requests.RequestException as erro:
        return 0, f"erro rede: {type(erro).__name__}"


def verificar_todas_fontes() -> None:
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)

    coleta = cfg_fontes["coleta"]
    minimo_palavras = cfg_treino["dados"]["minimo_palavras"]
    atraso = float(coleta["atraso_requisicao_segundos"])
    tempo_limite = int(coleta["tempo_limite_segundos"])
    cabecalhos = {"User-Agent": coleta["agente_usuario"]}

    print(
        f"{'Fonte':<18} | {'Grupo':<6} | {'RSS':<8} | {'Itens':<5} | "
        f"{'Palavras (2 amostras)':<21} | {'Diagnostico'}"
    )
    print("-" * 92)

    for fonte in cfg_fontes["fontes"]:
        url_feed = fonte["urls_feed"][0]
        status_rss = "ERRO"
        qtd_itens = 0
        amostras = []
        diagnostico = ""

        try:
            resp_feed = requests.get(url_feed, headers=cabecalhos, timeout=tempo_limite)
            status_rss = f"HTTP {resp_feed.status_code}"

            if resp_feed.status_code == 200:
                feed = feedparser.parse(resp_feed.content)
                qtd_itens = len(feed.entries)

                if qtd_itens == 0:
                    diagnostico = "feed sem entradas"
                else:
                    for entrada in feed.entries[:2]:
                        link = entrada.get("link")
                        if not link:
                            continue
                        time.sleep(atraso)
                        palavras, status_art = testar_artigo(link, cabecalhos, tempo_limite)
                        amostras.append(f"{palavras} ({status_art})")

                    palavras_validas = [
                        int(item.split()[0]) for item in amostras if "(ok)" in item
                    ]
                    if palavras_validas and max(palavras_validas) >= minimo_palavras:
                        diagnostico = "OK"
                    else:
                        diagnostico = f"baixo volume / possivel paywall (min={minimo_palavras})"
            else:
                diagnostico = "falha ao acessar feed"
        except requests.RequestException as erro:
            diagnostico = f"erro conexao ({type(erro).__name__})"

        texto_amostras = ", ".join(amostras) if amostras else "-"
        print(
            f"{fonte['id']:<18} | {fonte['grupo_divisao']:<6} | {status_rss:<8} | "
            f"{qtd_itens:<5} | {texto_amostras:<21} | {diagnostico}"
        )


if __name__ == "__main__":
    verificar_todas_fontes()