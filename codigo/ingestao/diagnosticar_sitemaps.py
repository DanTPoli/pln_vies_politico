import json
from pathlib import Path
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import gzip

import requests
import yaml

from codigo.ingestao.coletar_noticias import (
    CAMINHO_FONTES,
    CAMINHO_TREINO,
    carregar_urls_existentes,
    carregar_yaml,
    dominio_limpo,
    extrair_filhos_sitemap,
    url_parece_artigo,
)


def primeira_url_salva(caminho_jsonl: Path) -> str | None:
    if not caminho_jsonl.exists():
        return None
    with caminho_jsonl.open("r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            linha = linha.strip()
            if not linha:
                continue
            try:
                reg = json.loads(linha)
                if reg.get("url"):
                    return reg["url"]
            except json.JSONDecodeError:
                continue
    return None


def inspecionar_xml(
    url: str,
    cabecalhos: dict,
    tempo_limite: int,
    sessao: requests.Session,
) -> tuple[int | str, ET.Element | None]:
    try:
        resp = sessao.get(url, headers=cabecalhos, timeout=(10, tempo_limite))
        if resp.status_code != 200 or not resp.content:
            return resp.status_code, None
        conteudo = resp.content
        if url.endswith(".gz") or conteudo[:2] == b"\x1f\x8b":
            conteudo = gzip.decompress(conteudo)
        return resp.status_code, ET.fromstring(conteudo)
    except requests.RequestException as erro:
        return type(erro).__name__, None
    except (ET.ParseError, OSError) as erro:
        return f"XML:{type(erro).__name__}", None


def diagnosticar_incompletas() -> None:
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)

    dir_brutos = Path(cfg_treino["dados"]["diretorio_brutos"])
    cfg_coleta = cfg_fontes["coleta"]
    meta = int(cfg_coleta["maximo_artigos_por_fonte"])
    tempo_limite = int(cfg_coleta["tempo_limite_segundos"])
    cabecalhos = {"User-Agent": cfg_coleta["agente_usuario"]}
    segmentos_excluidos = [s.lower() for s in cfg_coleta.get("segmentos_url_excluidos", [])]

    with requests.Session() as sessao:
        for fonte in cfg_fontes["fontes"]:
            id_fonte = fonte["id"]
            caminho_jsonl = dir_brutos / f"{id_fonte}.jsonl"
            existentes = carregar_urls_existentes(caminho_jsonl)

            if len(existentes) >= meta:
                continue

            url_ref = primeira_url_salva(caminho_jsonl) or fonte["urls_feed"][0]
            analisada = urlparse(url_ref)
            base = f"{analisada.scheme}://{analisada.netloc}"
            dominio = dominio_limpo(url_ref)
            padroes_obrig = [p.lower() for p in fonte.get("padroes_url_obrigatorios", [])]

            print("=" * 78)
            print(f"FONTE: {id_fonte} ({len(existentes)}/{meta} artigos) | Base: {base}")

            sitemaps_robots = []
            try:
                resp_robots = sessao.get(
                    f"{base}/robots.txt", headers=cabecalhos, timeout=(10, tempo_limite)
                )
                print(f"  robots.txt -> HTTP {resp_robots.status_code}")
                if resp_robots.status_code == 200:
                    for linha in resp_robots.text.splitlines():
                        if linha.lower().startswith("sitemap:"):
                            sitemaps_robots.append(linha.split(":", 1)[1].strip())
            except requests.RequestException as erro:
                print(f"  robots.txt -> {type(erro).__name__}")

            print(f"  Sitemaps listados no robots.txt ({len(sitemaps_robots)}):")
            for sm in sitemaps_robots[:12]:
                print(f"    * {sm}")
            if len(sitemaps_robots) > 12:
                print(f"    ... (+{len(sitemaps_robots) - 12} outros)")

            candidatos = list(dict.fromkeys(
                sitemaps_robots
                + [
                    f"{base}/news-sitemap.xml",
                    f"{base}/sitemap_index.xml",
                    f"{base}/sitemap.xml",
                    f"{base}/portuguese/sitemap.xml",
                ]
            ))

            print("  Teste dos candidatos:")
            for url_sm in candidatos[:10]:
                status, raiz = inspecionar_xml(url_sm, cabecalhos, tempo_limite, sessao)
                if raiz is None:
                    print(f"    - [{status}] {url_sm}")
                    continue

                urls = extrair_filhos_sitemap(raiz, "url")
                subs = extrair_filhos_sitemap(raiz, "sitemap")
                if urls:
                    validas = [
                        loc
                        for loc, _ in urls
                        if url_parece_artigo(loc, dominio, padroes_obrig, segmentos_excluidos)
                    ]
                    print(
                        f"    - [OK - Lista] {url_sm} -> {len(urls)} URLs "
                        f"({len(validas)} passam no filtro)"
                    )
                elif subs:
                    exemplos = ", ".join(s[0].split("/")[-1] for s in subs[:4])
                    print(
                        f"    - [OK - Indice] {url_sm} -> {len(subs)} sub-sitemaps "
                        f"(ex.: {exemplos})"
                    )
                else:
                    print(f"    - [OK - Vazio] {url_sm}")


if __name__ == "__main__":
    diagnosticar_incompletas()