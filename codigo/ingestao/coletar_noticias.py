import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import feedparser
import requests
from tqdm import tqdm
import trafilatura
import yaml

from codigo.preprocessamento.limpar_noticias import detectar_idioma_texto


CAMINHO_FONTES = Path("configuracoes/fontes.yaml")
CAMINHO_TREINO = Path("configuracoes/treino.yaml")

EXTENSOES_IGNORADAS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg",
    ".pdf", ".xml", ".mp3", ".mp4", ".css", ".js", ".zip",
)
SEGMENTOS_ESTRUTURAIS_IGNORADOS = (
    "/tag/", "/tags/", "/categoria/", "/categorias/", "/category/",
    "/autor/", "/autores/", "/author/", "/page/", "/pagina/",
    "/busca/", "/search/", "/contato", "/sobre", "/expediente",
    "/assine", "/anuncie", "/privacidade", "/termos", "/web-stories/",
    "/topics/", "/foto/", "/fotos/", "/galeria/",
)
SITEMAPS_IGNORADOS = (
    "category", "categoria", "tag", "author", "autor", "page-sitemap",
    "image", "video", "podcast", "product", "web-story", "attachment",
    "esporte", "sport", "entretenimento", "famosos", "receita", "horoscopo",
    "sitemap-root", "postlift",
)

PALAVRAS_SLUG_EN_EXCLUSIVAS = {
    "the", "and", "with", "from", "that", "this", "their", "they", "have",
    "has", "been", "were", "which", "would", "amid", "after", "against",
    "into", "about", "between", "under", "through", "without", "within",
    "says", "needs", "calls", "warn", "warns", "who", "why", "how",
    "what", "where", "when", "brazils", "brazilian",
}


def slug_parece_ingles(url: str) -> bool:
    caminho = urlparse(url).path.strip("/").lower()
    if not caminho:
        return False
    slug = caminho.split("/")[-1]
    palavras = [p for p in re.split(r"[^a-z]+", slug) if len(p) >= 3]
    qtd_en = sum(1 for p in palavras if p in PALAVRAS_SLUG_EN_EXCLUSIVAS)
    return qtd_en >= 2


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def dominio_limpo(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def normalizar_url(url: str) -> str:
    if not url:
        return ""
    analisada = urlparse(url.strip())
    if not analisada.scheme or not analisada.netloc:
        return url.strip()
    caminho = analisada.path.rstrip("/") or "/"
    return f"{analisada.scheme}://{analisada.netloc}{caminho}"


def calcular_data_corte(janela_dias: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=janela_dias)


def artigo_dentro_da_janela(data_str: str, data_corte: datetime) -> bool:
    if not data_str:
        return False
    trecho = data_str.strip()[:10]
    try:
        dt = datetime.strptime(trecho, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return dt >= data_corte
    except ValueError:
        return False


def contem_frase_descarte(texto: str, frases_descarte: list[str]) -> bool:
    if not frases_descarte:
        return False
    texto_min = texto.lower()
    return any(frase in texto_min for frase in frases_descarte)


def url_parece_artigo(
    url: str,
    dominio_esperado: str,
    padroes_obrigatorios: list[str] | None = None,
    segmentos_excluidos: list[str] | None = None,
) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False

    analisada = urlparse(url)
    if dominio_limpo(url) != dominio_esperado:
        return False

    caminho = analisada.path.lower()
    if len(caminho.strip("/")) < 15:
        return False
    if caminho.endswith(EXTENSOES_IGNORADAS):
        return False
    if any(seg in caminho for seg in SEGMENTOS_ESTRUTURAIS_IGNORADOS):
        return False
    if segmentos_excluidos and any(seg in caminho for seg in segmentos_excluidos):
        return False
    if padroes_obrigatorios and not any(p in caminho for p in padroes_obrigatorios):
        return False
    if padroes_obrigatorios and not any(p in caminho for p in padroes_obrigatorios):
        return False
    if slug_parece_ingles(url):
        return False
    return True


def carregar_urls_existentes(caminho_jsonl: Path) -> set[str]:
    urls = set()
    if not caminho_jsonl.exists():
        return urls

    with caminho_jsonl.open("r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            linha = linha.strip()
            if not linha:
                continue
            try:
                registro = json.loads(linha)
                if registro.get("url"):
                    urls.add(normalizar_url(registro["url"]))
            except json.JSONDecodeError:
                continue
    return urls


def buscar_urls_rss(
    urls_feed: list[str],
    cabecalhos: dict,
    tempo_limite: int,
    sessao: requests.Session | None = None,
) -> list[str]:
    cliente = sessao or requests
    urls = []
    vistas = set()
    for url_feed in urls_feed:
        try:
            resp = cliente.get(url_feed, headers=cabecalhos, timeout=(10, tempo_limite))
            if resp.status_code != 200:
                continue
            feed = feedparser.parse(resp.content)
            for entrada in feed.entries:
                link = normalizar_url(entrada.get("link") or "")
                if link and link not in vistas:
                    vistas.add(link)
                    urls.append(link)
        except requests.RequestException:
            continue
    return urls


def baixar_xml(
    url: str,
    cabecalhos: dict,
    tempo_limite: int,
    sessao: requests.Session | None = None,
    tentativas: int = 2,
) -> ET.Element | None:
    cliente = sessao or requests
    timeout_leitura = max(tempo_limite, 25)
    for tentativa in range(tentativas):
        try:
            resp = cliente.get(url, headers=cabecalhos, timeout=(10, timeout_leitura))
            if resp.status_code != 200 or not resp.content:
                if tentativa + 1 < tentativas:
                    time.sleep(1.0)
                    continue
                return None
            conteudo = resp.content
            if url.endswith(".gz") or conteudo[:2] == b"\x1f\x8b":
                conteudo = gzip.decompress(conteudo)
            return ET.fromstring(conteudo)
        except (requests.RequestException, ET.ParseError, OSError):
            if tentativa + 1 < tentativas:
                time.sleep(1.0)
                continue
            return None
    return None


def extrair_filhos_sitemap(raiz: ET.Element, nome_tag: str) -> list[tuple[str, str]]:
    itens = []
    for elem in raiz.iter():
        if elem.tag.endswith(nome_tag):
            loc = ""
            lastmod = ""
            for filho in elem:
                if filho.tag.endswith("loc") and filho.text:
                    loc = filho.text.strip()
                elif filho.tag.endswith("lastmod") and filho.text:
                    lastmod = filho.text.strip()
            if loc:
                itens.append((loc, lastmod))
    return itens


def chave_numerica_url(url: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", url))


def prioridade_sitemap(
    url_sm: str,
    lastmod: str,
    termos_chave: list[str],
) -> tuple[int, int, str, tuple[int, ...]]:
    url_min = url_sm.lower()
    bate_termo = 1 if any(t in url_min for t in termos_chave) else 0
    eh_noticia = (
        1
        if any(p in url_min for p in ("news", "noticia", "post", "artigo", "materia"))
        else 0
    )
    return (bate_termo, eh_noticia, lastmod, chave_numerica_url(url_min))


def buscar_urls_sitemap(
    url_referencia: str,
    cabecalhos: dict,
    tempo_limite: int,
    limite_candidatos: int,
    sitemaps_explicitos: list[str] | None = None,
    padroes_obrigatorios: list[str] | None = None,
    segmentos_excluidos: list[str] | None = None,
    max_sub_sitemaps: int = 30,
    urls_ignoradas: set[str] | None = None,
    sessao: requests.Session | None = None,
) -> list[str]:
    cliente = sessao or requests
    analisada = urlparse(url_referencia)
    base = f"{analisada.scheme}://{analisada.netloc}"
    dominio = dominio_limpo(url_referencia)
    termos_chave = [p.strip("/").lower() for p in (padroes_obrigatorios or []) if p.strip("/")]

    if sitemaps_explicitos:
        candidatos_sitemap = list(sitemaps_explicitos)
    else:
        candidatos_sitemap = []
        try:
            resp_robots = cliente.get(
                f"{base}/robots.txt", headers=cabecalhos, timeout=(10, tempo_limite)
            )
            if resp_robots.status_code == 200:
                for linha in resp_robots.text.splitlines():
                    if linha.lower().startswith("sitemap:"):
                        url_sm = linha.split(":", 1)[1].strip()
                        if url_sm and url_sm not in candidatos_sitemap:
                            candidatos_sitemap.append(url_sm)
        except requests.RequestException:
            pass

        for padrao in ("/news-sitemap.xml", "/sitemap_index.xml", "/sitemap.xml"):
            url_padrao = f"{base}{padrao}"
            if url_padrao not in candidatos_sitemap:
                candidatos_sitemap.append(url_padrao)

        candidatos_sitemap.sort(
            key=lambda u: prioridade_sitemap(u, "", termos_chave),
            reverse=True,
        )

    urls_encontradas = []
    vistas = set(urls_ignoradas or set())

    for url_sm in candidatos_sitemap[:15]:
        if len(urls_encontradas) >= limite_candidatos:
            break

        raiz = baixar_xml(url_sm, cabecalhos, tempo_limite, sessao=sessao)
        if raiz is None:
            continue

        entradas_url = extrair_filhos_sitemap(raiz, "url")
        if entradas_url:
            entradas_url.sort(key=lambda x: x[1], reverse=True)
            for loc, _ in entradas_url:
                loc_norm = normalizar_url(loc)
                if loc_norm not in vistas and url_parece_artigo(
                    loc_norm, dominio, padroes_obrigatorios, segmentos_excluidos
                ):
                    vistas.add(loc_norm)
                    urls_encontradas.append(loc_norm)
                    if len(urls_encontradas) >= limite_candidatos:
                        break
            continue

        sub_sitemaps = [
            item
            for item in extrair_filhos_sitemap(raiz, "sitemap")
            if not any(ig in item[0].lower() for ig in SITEMAPS_IGNORADOS)
        ]
        sub_sitemaps.sort(
            key=lambda item: prioridade_sitemap(item[0], item[1], termos_chave),
            reverse=True,
        )

        for url_sub, _ in sub_sitemaps[:max_sub_sitemaps]:
            if len(urls_encontradas) >= limite_candidatos:
                break
            time.sleep(0.4)
            sub_raiz = baixar_xml(url_sub, cabecalhos, tempo_limite, sessao=sessao)
            if sub_raiz is None:
                continue
            sub_urls = extrair_filhos_sitemap(sub_raiz, "url")
            sub_urls.sort(key=lambda x: x[1], reverse=True)
            for loc, _ in sub_urls:
                loc_norm = normalizar_url(loc)
                if loc_norm not in vistas and url_parece_artigo(
                    loc_norm, dominio, padroes_obrigatorios, segmentos_excluidos
                ):
                    vistas.add(loc_norm)
                    urls_encontradas.append(loc_norm)
                    if len(urls_encontradas) >= limite_candidatos:
                        break

    return urls_encontradas


def buscar_urls_listagem_paginada(
    urls_base: list[str],
    formato_paginacao: str,
    dominio: str,
    cabecalhos: dict,
    tempo_limite: int,
    limite_candidatos: int,
    padroes_obrigatorios: list[str] | None = None,
    segmentos_excluidos: list[str] | None = None,
    max_paginas: int = 25,
    deslocamento_paginacao: int = 0,
    urls_ignoradas: set[str] | None = None,
    sessao: requests.Session | None = None,
) -> list[str]:
    cliente = sessao or requests
    urls_encontradas = []
    vistas = set(urls_ignoradas or set())

    for url_base in urls_base:
        if len(urls_encontradas) >= limite_candidatos:
            break

        links_pagina_anterior: set[str] = set()
        for pagina in range(1, max_paginas + 1):
            if len(urls_encontradas) >= limite_candidatos:
                break

            if pagina == 1:
                url_pagina = url_base
            else:
                num_pagina = pagina + deslocamento_paginacao
                url_fmt = (
                    url_base
                    if url_base.endswith("/") or "?" in formato_paginacao
                    else f"{url_base}/"
                )
                url_pagina = formato_paginacao.format(url=url_fmt, pagina=num_pagina)

            try:
                time.sleep(0.6)
                resp = cliente.get(url_pagina, headers=cabecalhos, timeout=(10, tempo_limite))
                if resp.status_code != 200:
                    break

                sopa = BeautifulSoup(resp.text, "html.parser")
                encontrados_pagina: set[str] = set()
                for ancora in sopa.find_all("a", href=True):
                    link_abs = normalizar_url(urljoin(url_pagina, ancora["href"]))
                    if url_parece_artigo(
                        link_abs, dominio, padroes_obrigatorios, segmentos_excluidos
                    ):
                        encontrados_pagina.add(link_abs)
                        if link_abs not in vistas:
                            vistas.add(link_abs)
                            urls_encontradas.append(link_abs)
                            if len(urls_encontradas) >= limite_candidatos:
                                break

                if not encontrados_pagina or encontrados_pagina == links_pagina_anterior:
                    break
                links_pagina_anterior = encontrados_pagina
            except requests.RequestException:
                break

    return urls_encontradas


def extrair_noticia(
    url: str,
    cabecalhos: dict,
    tempo_limite: int,
    sessao: requests.Session | None = None,
) -> tuple[dict | None, str]:
    cliente = sessao or requests
    try:
        resposta = cliente.get(url, headers=cabecalhos, timeout=(10, tempo_limite))
        if resposta.status_code != 200:
            return None, f"HTTP {resposta.status_code}"

        extraido_json = trafilatura.extract(
            resposta.text,
            url=url,
            output_format="json",
            with_metadata=True,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
        )
        if not extraido_json:
            return None, "sem_texto"

        return json.loads(extraido_json), "ok"
    except requests.RequestException as erro:
        return None, type(erro).__name__
    except json.JSONDecodeError:
        return None, "json_invalido"


def coletar_fonte(
    fonte: dict,
    cfg_coleta: dict,
    minimo_palavras: int,
    diretorio_brutos: Path,
    posicao_barra: int = 0,
) -> dict:
    id_fonte = fonte["id"]
    caminho_saida = diretorio_brutos / f"{id_fonte}.jsonl"
    urls_existentes = carregar_urls_existentes(caminho_saida)

    meta_artigos = int(cfg_coleta["maximo_artigos_por_fonte"])
    atraso = float(cfg_coleta["atraso_requisicao_segundos"])
    tempo_limite = int(cfg_coleta["tempo_limite_segundos"])
    janela_dias = int(cfg_coleta.get("janela_maxima_dias", 365))
    data_corte = calcular_data_corte(janela_dias)
    bonus_opiniao = float(cfg_coleta.get("bonus_intensidade_opiniao", 0.20))
    max_sub_sitemaps = int(cfg_coleta.get("max_sub_sitemaps", 30))
    max_paginas = int(cfg_coleta.get("max_paginas_listagem", 25))
    max_falhas_seguidas = int(cfg_coleta.get("max_falhas_seguidas", 60))

    segmentos_excluidos = [
        s.lower() for s in cfg_coleta.get("segmentos_url_excluidos", [])
    ]
    frases_descarte = [
        f.lower() for f in cfg_coleta.get("frases_descarte_artigo", [])
    ]
    padroes_obrigatorios = [
        p.lower() for p in fonte.get("padroes_url_obrigatorios", [])
    ]
    padroes_opiniao = [p.lower() for p in fonte.get("padroes_url_opiniao", [])]
    usar_sitemap = bool(fonte.get("usar_sitemap", True))
    sitemaps_explicitos = fonte.get("sitemaps_explicitos", [])
    urls_listagem = fonte.get("urls_listagem_paginada", [])
    formato_paginacao = fonte.get("formato_paginacao", "{url}page/{pagina}/")
    deslocamento_paginacao = int(fonte.get("deslocamento_paginacao", 0))
    cabecalhos = {"User-Agent": cfg_coleta["agente_usuario"]}

    if len(urls_existentes) >= meta_artigos:
        return {
            "fonte": id_fonte,
            "total": len(urls_existentes),
            "novos_rss": 0,
            "novos_sitemap": 0,
            "novos_paginacao": 0,
            "descartados": 0,
            "amostras_descarte": [],
        }

    faltantes = meta_artigos - len(urls_existentes)
    limite_candidatos = max(faltantes * 4, 300)

    with requests.Session() as sessao:
        fila: list[tuple[str, str]] = []
        vistas = set(urls_existentes)

        # 1. Descobre URLs via RSS
        urls_rss = buscar_urls_rss(
            fonte["urls_feed"], cabecalhos, tempo_limite, sessao=sessao
        )
        url_referencia = (
            urls_rss[0]
            if urls_rss
            else (urls_listagem[0] if urls_listagem else fonte["urls_feed"][0])
        )
        dominio_ref = dominio_limpo(url_referencia)

        for url in urls_rss:
            if url not in vistas and url_parece_artigo(
                url, dominio_ref, padroes_obrigatorios, segmentos_excluidos
            ):
                vistas.add(url)
                fila.append((url, "rss"))

        # 2. Complementa via Sitemap XML (quando habilitado para a fonte)
        if usar_sitemap and len(fila) < int(faltantes * 2.0):
            urls_sm = buscar_urls_sitemap(
                url_referencia=url_referencia,
                cabecalhos=cabecalhos,
                tempo_limite=tempo_limite,
                limite_candidatos=limite_candidatos,
                sitemaps_explicitos=sitemaps_explicitos,
                padroes_obrigatorios=padroes_obrigatorios,
                segmentos_excluidos=segmentos_excluidos,
                max_sub_sitemaps=max_sub_sitemaps,
                urls_ignoradas=vistas,
                sessao=sessao,
            )
            for url in urls_sm:
                if url not in vistas:
                    vistas.add(url)
                    fila.append((url, "sitemap"))

        # 3. Complementa via paginacao de editorias
        if len(fila) < int(faltantes * 2.0) and urls_listagem:
            urls_pag = buscar_urls_listagem_paginada(
                urls_base=urls_listagem,
                formato_paginacao=formato_paginacao,
                dominio=dominio_ref,
                cabecalhos=cabecalhos,
                tempo_limite=tempo_limite,
                limite_candidatos=max(limite_candidatos - len(fila), faltantes * 2),
                padroes_obrigatorios=padroes_obrigatorios,
                segmentos_excluidos=segmentos_excluidos,
                max_paginas=max_paginas,
                deslocamento_paginacao=deslocamento_paginacao,
                urls_ignoradas=vistas,
                sessao=sessao,
            )
            for url in urls_pag:
                if url not in vistas:
                    vistas.add(url)
                    fila.append((url, "paginacao"))

        novos_rss = 0
        novos_sitemap = 0
        novos_paginacao = 0
        descartados = 0
        testadas = 0
        falhas_seguidas = 0
        amostras_descarte: list[str] = []

        barra = tqdm(
            total=faltantes,
            desc=f"{id_fonte:<16}",
            unit="art",
            position=posicao_barra,
            leave=True,
            dynamic_ncols=True,
        )

        with caminho_saida.open("a", encoding="utf-8") as arquivo:
            for url, origem in fila:
                if (novos_rss + novos_sitemap + novos_paginacao) >= faltantes:
                    break

                if falhas_seguidas >= max_falhas_seguidas:
                    tqdm.write(
                        f"[AVISO] {id_fonte}: interrompida apos {max_falhas_seguidas} descartes seguidos."
                    )
                    break

                time.sleep(atraso)
                testadas += 1
                dados, motivo = extrair_noticia(
                    url, cabecalhos, tempo_limite, sessao=sessao
                )

                if not dados or not dados.get("text"):
                    descartados += 1
                    falhas_seguidas += 1
                    amostras_descarte.append(f"{motivo} | {url}")
                    barra.set_postfix(test=testadas, desc=descartados, ultimo=motivo)
                    continue

                data_pub = (dados.get("date") or "").strip()
                if not artigo_dentro_da_janela(data_pub, data_corte):
                    descartados += 1
                    falhas_seguidas += 1
                    motivo_data = f"antigo({data_pub or 'sem_data'})"
                    amostras_descarte.append(f"{motivo_data} | {url}")
                    barra.set_postfix(test=testadas, desc=descartados, ultimo="antigo")
                    continue

                texto = dados["text"].strip()
                qtd_palavras = len(texto.split())
                if qtd_palavras < minimo_palavras:
                    descartados += 1
                    falhas_seguidas += 1
                    motivo_curto = f"curto({qtd_palavras}p)"
                    amostras_descarte.append(f"{motivo_curto} | {url}")
                    barra.set_postfix(test=testadas, desc=descartados, ultimo=motivo_curto)
                    continue

                idioma = detectar_idioma_texto(texto)
                if idioma != "pt":
                    descartados += 1
                    falhas_seguidas += 1
                    motivo_idioma = f"idioma({idioma})"
                    amostras_descarte.append(f"{motivo_idioma} | {url}")
                    barra.set_postfix(test=testadas, desc=descartados, ultimo=motivo_idioma)
                    continue

                if contem_frase_descarte(texto, frases_descarte):
                    descartados += 1
                    falhas_seguidas += 1
                    amostras_descarte.append(f"review/ruido | {url}")
                    barra.set_postfix(test=testadas, desc=descartados, ultimo="ruido")
                    continue

                falhas_seguidas = 0
                eh_opiniao = any(padrao in url.lower() for padrao in padroes_opiniao)
                intensidade_rotulo = float(fonte["intensidade_padrao"])
                if eh_opiniao:
                    intensidade_rotulo = min(1.0, round(intensidade_rotulo + bonus_opiniao, 4))

                registro = {
                    "url": url,
                    "id_fonte": id_fonte,
                    "nome_fonte": fonte["nome"],
                    "grupo_divisao": fonte["grupo_divisao"],
                    "espectro": fonte["espectro"],
                    "origem_descoberta": origem,
                    "titulo": (dados.get("title") or "").strip(),
                    "autor": (dados.get("author") or "").strip(),
                    "data_publicacao": data_pub,
                    "data_coleta": datetime.now(timezone.utc).isoformat(),
                    "texto_bruto": texto,
                    "qtd_palavras": qtd_palavras,
                    "eh_opiniao": eh_opiniao,
                    "direcao_rotulo": float(fonte["direcao_padrao"]),
                    "intensidade_rotulo": intensidade_rotulo,
                }

                arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
                arquivo.flush()

                if origem == "rss":
                    novos_rss += 1
                elif origem == "sitemap":
                    novos_sitemap += 1
                else:
                    novos_paginacao += 1
                barra.update(1)
                barra.set_postfix(test=testadas, desc=descartados, ultimo="ok")

        barra.close()

    novos_total = novos_rss + novos_sitemap + novos_paginacao
    return {
        "fonte": id_fonte,
        "total": len(urls_existentes) + novos_total,
        "novos_rss": novos_rss,
        "novos_sitemap": novos_sitemap,
        "novos_paginacao": novos_paginacao,
        "descartados": descartados,
        "amostras_descarte": amostras_descarte[-3:] if novos_total < faltantes else [],
    }


def executar_coleta(id_fonte_alvo: str | None = None, sequencial: bool = False) -> None:
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)

    diretorio_brutos = Path(cfg_treino["dados"]["diretorio_brutos"])
    diretorio_brutos.mkdir(parents=True, exist_ok=True)
    minimo_palavras = int(cfg_treino["dados"]["minimo_palavras"])

    fontes = cfg_fontes["fontes"]
    if id_fonte_alvo:
        fontes = [f for f in fontes if f["id"] == id_fonte_alvo]
        if not fontes:
            raise ValueError(f"Fonte '{id_fonte_alvo}' nao encontrada em {CAMINHO_FONTES}")

    resultados_por_id: dict[str, dict] = {}
    paralelismo = int(cfg_fontes["coleta"].get("paralelismo_fontes", len(fontes)))
    usar_paralelo = (not sequencial) and (len(fontes) > 1) and (paralelismo > 1)

    if usar_paralelo:
        meta = int(cfg_fontes["coleta"]["maximo_artigos_por_fonte"])
        pendentes = [
            f
            for f in fontes
            if len(carregar_urls_existentes(diretorio_brutos / f"{f['id']}.jsonl")) < meta
        ]
        ja_completas = [f for f in fontes if f not in pendentes]
        for f in ja_completas:
            qtd = len(carregar_urls_existentes(diretorio_brutos / f"{f['id']}.jsonl"))
            resultados_por_id[f["id"]] = {
                "fonte": f["id"],
                "total": qtd,
                "novos_rss": 0,
                "novos_sitemap": 0,
                "novos_paginacao": 0,
                "descartados": 0,
                "amostras_descarte": [],
            }

        if pendentes:
            print(
                f"Coletando em paralelo {len(pendentes)} fonte(s) pendente(s) "
                f"(janela: ultimos {cfg_fontes['coleta'].get('janela_maxima_dias', 365)} dias)...\n"
            )
            with ThreadPoolExecutor(max_workers=min(paralelismo, len(pendentes))) as executor:
                futuros = {
                    executor.submit(
                        coletar_fonte,
                        fonte,
                        cfg_fontes["coleta"],
                        minimo_palavras,
                        diretorio_brutos,
                        indice,
                    ): fonte["id"]
                    for indice, fonte in enumerate(pendentes)
                }
                for futuro in as_completed(futuros):
                    id_f = futuros[futuro]
                    resultados_por_id[id_f] = futuro.result()
            print("\n" * (len(pendentes) + 1))
    else:
        for fonte in fontes:
            res = coletar_fonte(
                fonte=fonte,
                cfg_coleta=cfg_fontes["coleta"],
                minimo_palavras=minimo_palavras,
                diretorio_brutos=diretorio_brutos,
                posicao_barra=0,
            )
            resultados_por_id[fonte["id"]] = res

    print("Resumo da coleta (dados/01_brutos):")
    print(
        f"{'Fonte':<18} | {'Total':<5} | {'RSS':<4} | {'Sitemap':<7} | "
        f"{'Pagin.':<6} | {'Descartados'}"
    )
    print("-" * 70)
    for fonte in fontes:
        item = resultados_por_id[fonte["id"]]
        print(
            f"{item['fonte']:<18} | {item['total']:<5} | "
            f"{item['novos_rss']:<4} | {item['novos_sitemap']:<7} | "
            f"{item['novos_paginacao']:<6} | {item['descartados']}"
        )

    for fonte in fontes:
        item = resultados_por_id[fonte["id"]]
        if item["amostras_descarte"]:
            print(f"\nExemplos de descarte em {item['fonte']} (nao atingiu a meta):")
            for ex in item["amostras_descarte"]:
                print(f"  - {ex}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Coletor hibrido paralelo com filtro temporal e de idioma."
    )
    parser.add_argument(
        "--fonte",
        type=str,
        default=None,
        help="ID de uma unica fonte para coletar (opcional; sem isso coleta todas).",
    )
    parser.add_argument(
        "--sequencial",
        action="store_true",
        help="Executa uma fonte por vez em vez de paralelo.",
    )
    args = parser.parse_args()
    executar_coleta(id_fonte_alvo=args.fonte, sequencial=args.sequencial)