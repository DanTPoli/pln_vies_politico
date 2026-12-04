import json
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import requests

from codigo.ingestao.coletar_noticias import (
    CAMINHO_FONTES,
    CAMINHO_TREINO,
    baixar_xml,
    carregar_yaml,
    extrair_filhos_sitemap,
)


def diagnosticar_agencia_brasil(cabecalhos: dict) -> None:
    print("=== 1. AGENCIA BRASIL: ONDE ESTAO AS NOTICIAS DE 2026? ===")
    with requests.Session() as sessao:
        resp_rob = sessao.get(
            "https://agenciabrasil.ebc.com.br/robots.txt", headers=cabecalhos, timeout=15
        )
        sitemaps = [
            linha.split(":", 1)[1].strip()
            for linha in resp_rob.text.splitlines()
            if linha.lower().startswith("sitemap:")
        ]
        print(f"Sitemaps no robots.txt ({len(sitemaps)}): {sitemaps[:5]}")

        for url_sm in sitemaps[:3]:
            raiz = baixar_xml(url_sm, cabecalhos, 20, sessao=sessao)
            if raiz is None:
                print(f"  - Falha XML: {url_sm}")
                continue
            subs = extrair_filhos_sitemap(raiz, "sitemap")
            urls = extrair_filhos_sitemap(raiz, "url")
            if subs:
                print(f"  - Indice {url_sm}: {len(subs)} sub-sitemaps")
                print(f"      Primeiros 3: {[s[0] for s in subs[:3]]}")
                print(f"      Ultimos 3  : {[s[0] for s in subs[-3:]]}")
            elif urls:
                print(f"  - Lista {url_sm}: {len(urls)} URLs (ex.: {urls[0][0]} | {urls[-1][0]})")

        print("\nTeste de paginas de listagem (HTML) da Agencia Brasil:")
        for pagina_url in [
            "https://agenciabrasil.ebc.com.br/ultimas",
            "https://agenciabrasil.ebc.com.br/ultimas?page=1",
            "https://agenciabrasil.ebc.com.br/politica",
            "https://agenciabrasil.ebc.com.br/economia",
        ]:
            try:
                r = sessao.get(pagina_url, headers=cabecalhos, timeout=15)
                sopa = BeautifulSoup(r.text, "html.parser")
                links_2026 = sorted(
                    {
                        urljoin(pagina_url, a["href"])
                        for a in sopa.find_all("a", href=True)
                        if "/noticia/2026-" in a["href"]
                    }
                )
                print(
                    f"  - HTTP {r.status_code} | {len(links_2026):>2} links /noticia/2026- | {pagina_url}"
                )
                if links_2026:
                    print(f"      Exemplo: {links_2026[0]}")
            except requests.RequestException as erro:
                print(f"  - Erro {type(erro).__name__} | {pagina_url}")


def inspecionar_urls_ruido(dir_brutos: Path) -> None:
    print("\n=== 2. URLs DE RUIDO EM O ANTAGONISTA, REVISTA OESTE E BRASIL DE FATO ===")
    buscas = [
        ("o_antagonista", ["modo de preparo", "colheres de sopa", "amarelamento e queda"]),
        ("revista_oeste", ["climatempo", "o que saber antes de ir", "passeios para a família"]),
        ("brasil_de_fato", [" the ", " and ", " of "]),
    ]
    for id_fonte, termos in buscas:
        caminho = dir_brutos / f"{id_fonte}.jsonl"
        if not caminho.exists():
            continue
        encontradas = []
        with caminho.open("r", encoding="utf-8") as arquivo:
            for linha in arquivo:
                reg = json.loads(linha)
                txt = reg.get("texto_bruto", "").lower()
                if any(t in txt for t in termos):
                    encontradas.append(reg.get("url", ""))
        print(f"\n  [{id_fonte}] {len(encontradas)} artigos com termos de ruido. Exemplos de URL:")
        for u in encontradas[:8]:
            print(f"    - {u}")


if __name__ == "__main__":
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)
    cabecalhos = {"User-Agent": cfg_fontes["coleta"]["agente_usuario"]}
    diagnosticar_agencia_brasil(cabecalhos)
    inspecionar_urls_ruido(Path(cfg_treino["dados"]["diretorio_brutos"]))