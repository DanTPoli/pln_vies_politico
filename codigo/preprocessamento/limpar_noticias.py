import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse

import pandas as pd
import yaml


CAMINHO_FONTES = Path("configuracoes/fontes.yaml")
CAMINHO_TREINO = Path("configuracoes/treino.yaml")

# Palavras funcionais exclusivas para separar portugues de ingles/espanhol sem falsos positivos
PALAVRAS_PT_EXCLUSIVAS = {
    "não", "são", "dos", "das", "pelo", "pela", "também", "após", "até",
    "estão", "foram", "disse", "ainda", "uma", "mais", "sem", "hoje",
    "então", "isso", "esse", "essa", "você", "governo", "ano", "anos",
    "muito", "foi", "será", "nesta", "neste", "às", "aos", "têm", "fez",
    "afirmou", "declarou", "brasileiro", "brasileira", "segundo", "contra",
    "nos", "nas", "num", "numa", "seus", "suas", "ele", "ela", "eles",
    "elas", "seu", "sua", "sobre", "entre", "pode", "podem", "deve",
    "ministro", "presidente", "brasil",
}
PALAVRAS_EN_EXCLUSIVAS = {
    "the", "and", "with", "that", "from", "have", "has", "been", "this",
    "they", "their", "which", "would", "were", "about", "said", "also",
    "into", "between", "after", "other", "people", "government", "president",
    "country",
}
PALAVRAS_ES_EXCLUSIVAS = {
    "los", "las", "del", "pero", "según", "están", "también", "había",
    "gobierno", "año", "años", "hacia", "quienes", "mientras", "dijo",
    "muy", "cuando", "donde", "más", "fueron", "sin", "puede", "pueden",
}

# Padroes testados apos remover marcadores iniciais (-, *, emojis) da linha
PADROES_LINHA_RUIDO = [
    # Genericos de portais brasileiros
    r"^(leia tamb[eé]m|veja tamb[eé]m|saiba mais|confira tamb[eé]m|assista|ou[cç]a)\b.*$",
    r"^(siga|acompanhe|inscreva-se|receba|entre no|entre em nosso|fa[cç]a parte)\b.*(whatsapp|telegram|youtube|instagram|canal|newsletter|not[ií]cias|atualiza[cç][oõ]es).*$",
    r"^(baixe|dispon[ií]vel|acesse|novo app da)\b.*(app store|google play|play store|aplicativo|app|alertas).*$",
    r"^(apoie|contribua|assine|torne-se assinante|fa[cç]a uma assinatura)\b.*$",
    r"^.*jornalismo (independente|de qualidade|que importa|cr[ií]tico).*$",
    r"^(ou[cç]a|assista)\s+(ao|o|a)\s+(epis[oó]dio|v[ií]deo|podcast|programa)\b.*$",
    r"^(compartilhe|publique|imprima|comente|denuncie erro)\b.*$",
    r"^(foto|fotos|cr[eé]dito|cr[eé]ditos|imagem|reprodu[cç][aã]o|arte)\s*[:/-].*$",
    r"^(por|da|de)\s+(reda[cç][aã]o|ag[eê]ncia|reportagem)\b.*$",
    r"^(publicado|atualizado|editado|edi[cç][aã]o)\s+(em|por|:).*$",
    r"^com informa[cç][oõ]es\b.*$",
    r"^sob supervis[aã]o de\b.*$",
    r"^ver esse post no instagram\s*$",
    r"^(relembre o caso|nota [àa] imprensa|ag[eê]ncia brasil|para ouvir e assistir)\s*$",
    r"^todos os direitos reservados.*$",
    # Metadados de leitura e autoria (BBC Brasil)
    r"^author\s*,.*$",
    r"^role\s*,.*$",
    r"^tempo de leitura\s*:\s*\d+\s*min.*$",
    # Banners de campanha institucional (CartaCapital)
    r"^2026 j[aá] come[cç]ou\s*$",
    r"^a amea[cç]a bolsonarista n[aã]o foi derrotada\b.*$",
    r"^[àa]s v[eé]speras das elei[cç][oõ]es de 2026, o pa[ií]s volta\b.*$",
    r"^o combate [àa] desigualdade nos importa\b.*$",
    r"^se o bom jornalismo tamb[eé]m importa para voc[eê]\b.*$",
    r"^muita gente esqueceu o que escreveu, disse ou defendeu\b.*$",
    r"^estamos aqui, h[aá] mais de 30 anos, porque nos importamos\b.*$",
    # Rodapes de radio, Pix e aviso editorial (Brasil de Fato)
    r"^o jornal conex[aã]o\b.*vai ao ar.*$",
    r"^fa[cç]a uma (sugest[aã]o de reportagem|contribui[cç][aã]o via pix)\b.*$",
    r"^este [eé] um artigo de opini[aã]o e n[aã]o necessariamente representa\b.*$",
    # Widgets financeiros e creditos (Brasil 247)
    r"^fonte:\s*ag[eê]ncia xinhua\b.*$",
    r"^cota[cç][aã]o e gr[aá]ficos do tradingview\b.*$",
    r"^[úu]ltimos 12 meses at[eé]\b.*balan[cç]o mais recente.*$",
    r"^(receita l[ií]quida|dividendos e jcp|lucro l[ií]quido|d[ií]vida bruta/pl|margem l[ií]quida)\s*$",
    # Resumos de IA e guias climaticos (Revista Oeste)
    r"^confira o resumo que a\b.*fez pra voc[eê].*$",
    r"^receba nossas atualiza[cç][oõ]es.*$",
    r"^faixas baseadas nas m[eé]dias climatol[oó]gicas\b.*$",
    r"^o quadro abaixo mostra como o clima se comporta\b.*$",
    r"^(o que saber antes de ir|passeios para a fam[ií]lia inteira)\s*$",
    # Residuais identificados na segunda auditoria
    r"^usamos intelig[eê]ncia artificial para traduzir esta reportagem\b.*$",
    r"^aten[cç][aã]o:\s*o novo aplicativo n[aã]o est[aá] dispon[ií]vel\b.*$",
    r"^escolha a\b.*receba alertas de not[ií]cias\b.*$",
    r"^reporting from\s*,.*$",
    r"^(sobre a empresa|margem ebitda|outras a[cç][oõ]es da empresa)\s*$",
    r"^nenhum dividendo nem jcp nos [úu]ltimos\b.*$",
    r"^se voc[eê] tem algum posicionamento a acrescentar nesta mat[eé]ria\b.*$",
    r"^receba as not[ií]cias do\b.*telegram\b.*$",
    r"^assim como os demais programas da r[aá]dio\b.*$",
    r"^s[aã]o dezenas de r[aá]dios que fazem parte desta corrente.*$",
    r"^a sintonia da r[aá]dio\b.*$",
    r"^publicado na edi[cç][aã]o n[°º]\s*\d+\b.*$",
    r"^a opini[aã]o de colunistas e articulistas n[aã]o representa\b.*$",
    r"^este conte[úu]do foi criado com aux[ií]lio de intelig[eê]ncia artificial\b.*$",
    r"^conte[úu]do produzido com aux[ií]lio de ia\b.*$",
    # Chamadas "+ Leia mais / + Entenda", coluna No Ponto e metadados residuais
    r"^(leia mais|entenda mais|mais sobre)\b.*$",
    r"^entenda\b.*\b(revista\s+)?oeste\b.*$",
    r"^a coluna no ponto analisa e traz informa[cç][oõ]es\b.*$",
    r"^(?:[\w\s]{2,30},\s*)?com informa[cç][oõ]es\b.*$",
    r"^published\b.*$",
    r"^a ordem de apresenta[cç][aã]o da agenda dos candidatos\b.*$",
    # Rodapes residuais finais (Revista Oeste)
    r"^para entender pol[ií]tica\b.*$",
    r"^veja mais em\b.*$",
    r"^como interpretar not[ií]cias\b.*$",
    r"^mais artigos de\b.*$",
]
REGEX_LINHAS_RUIDO = [re.compile(p, re.IGNORECASE) for p in PADROES_LINHA_RUIDO]

REGEX_PREFIXO_MARCADOR = re.compile(r"^[\s\-*•–—>+📲📢🔔👉❗✅]+")
REGEX_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
REGEX_EMAIL = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
REGEX_ESPACOS = re.compile(r"[ \t]+")
REGEX_QUEBRAS = re.compile(r"\n{3,}")


def carregar_yaml(caminho: Path) -> dict:
    with caminho.open("r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def normalizar_url(url: str) -> str:
    if not url:
        return ""
    analisada = urlparse(url.strip())
    if not analisada.scheme or not analisada.netloc:
        return url.strip().rstrip("/")
    caminho = analisada.path.rstrip("/") or "/"
    return f"{analisada.scheme}://{analisada.netloc}{caminho}"


def detectar_idioma_texto(texto: str) -> str:
    tokens = re.findall(r"[a-zà-ÿ]+", texto.lower())
    if not tokens:
        return "vazio"

    qtd_pt = sum(1 for t in tokens if t in PALAVRAS_PT_EXCLUSIVAS)
    qtd_en = sum(1 for t in tokens if t in PALAVRAS_EN_EXCLUSIVAS)
    qtd_es = sum(1 for t in tokens if t in PALAVRAS_ES_EXCLUSIVAS)
    qtd_sinais_pt = sum(texto.lower().count(c) for c in ("ã", "õ", "ç"))

    if qtd_en >= 8 and qtd_en > qtd_pt:
        return "en"
    if qtd_es >= 8 and qtd_es > qtd_pt:
        return "es"
    if qtd_pt >= 2 or qtd_sinais_pt >= 2:
        return "pt"
    return "outro"


def normalizar_unicode_e_espacos(texto: str) -> str:
    if not texto:
        return ""
    texto = unicodedata.normalize("NFKC", texto)
    texto = texto.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = REGEX_URL.sub(" ", texto)
    texto = REGEX_EMAIL.sub(" ", texto)

    linhas_validas = []
    for linha in texto.split("\n"):
        linha_limpa = REGEX_ESPACOS.sub(" ", linha).strip()
        if not linha_limpa:
            linhas_validas.append("")
            continue

        linha_sem_marcador = REGEX_PREFIXO_MARCADOR.sub("", linha_limpa).strip()
        if not linha_sem_marcador:
            continue

        if len(linha_sem_marcador) <= 350 and any(
            r.match(linha_sem_marcador) for r in REGEX_LINHAS_RUIDO
        ):
            continue
        linhas_validas.append(linha_limpa)

    texto_final = "\n".join(linhas_validas)
    texto_final = REGEX_QUEBRAS.sub("\n\n", texto_final).strip()
    return texto_final


def compilar_regex_termos(termos: list[str]) -> list[re.Pattern]:
    termos_unicos = sorted(
        {t.strip() for t in termos if t and len(t.strip()) >= 2},
        key=len,
        reverse=True,
    )
    return [
        re.compile(rf"(?<!\w){re.escape(termo)}(?!\w)", re.IGNORECASE | re.UNICODE)
        for termo in termos_unicos
    ]


def mascarar_texto(
    texto: str,
    padroes_portal: list[re.Pattern],
    autor: str = "",
) -> tuple[str, int]:
    if not texto:
        return "", 0

    total_mascaras = 0
    resultado = texto

    for padrao in padroes_portal:
        resultado, qtd = padrao.subn("[PORTAL]", resultado)
        total_mascaras += qtd

    if autor:
        partes_autor = [
            p.strip()
            for p in re.split(r"[,;/]| e ", autor)
            if len(p.strip()) >= 5
        ]
        for padrao_autor in compilar_regex_termos(partes_autor):
            resultado, _ = padrao_autor.subn("[AUTOR]", resultado)

    resultado = re.sub(r"(\[PORTAL\]\s*){2,}", "[PORTAL] ", resultado)
    resultado = re.sub(r"(\[AUTOR\]\s*){2,}", "[AUTOR] ", resultado)
    return resultado.strip(), total_mascaras


def calcular_rotulos_por_fonte(
    dados_fonte: dict,
    eh_opiniao: bool,
    bonus_opiniao: float,
) -> tuple[float, float]:
    """Recalcula direcao e intensidade a partir da fonte no fontes.yaml.

    Replica a logica de supervisao distante de coletar_noticias.py: a direcao
    vem de direcao_padrao e a intensidade de intensidade_padrao; quando o artigo
    e opiniao, soma-se o bonus de intensidade (limitado a 1.0).
    """
    direcao = float(dados_fonte["direcao_padrao"])
    intensidade = float(dados_fonte["intensidade_padrao"])
    if eh_opiniao:
        intensidade = min(1.0, round(intensidade + bonus_opiniao, 4))
    return direcao, intensidade


def gerar_hash_conteudo(texto: str) -> str:
    so_alfanum = re.sub(r"\W+", "", texto.lower(), flags=re.UNICODE)
    return hashlib.sha256(so_alfanum.encode("utf-8")).hexdigest()


def limpar_todos_artigos(inspecionar: bool = False) -> None:
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)

    dir_brutos = Path(cfg_treino["dados"]["diretorio_brutos"])
    dir_intermediarios = Path(cfg_treino["dados"]["diretorio_intermediarios"])
    dir_intermediarios.mkdir(parents=True, exist_ok=True)
    minimo_palavras = int(cfg_treino["dados"]["minimo_palavras"])

    segmentos_excluidos = [
        s.lower() for s in cfg_fontes["coleta"].get("segmentos_url_excluidos", [])
    ]
    mapa_fontes = {f["id"]: f for f in cfg_fontes["fontes"]}
    bonus_opiniao = float(cfg_fontes["coleta"].get("bonus_intensidade_opiniao", 0.0))
    padroes_por_fonte = {
        id_f: compilar_regex_termos(dados_f.get("termos_mascarados", []))
        for id_f, dados_f in mapa_fontes.items()
    }

    registros_limpos = []
    estatisticas = {}
    urls_vistas = set()
    hashes_vistos = set()

    arquivos_jsonl = sorted(dir_brutos.glob("*.jsonl"))
    if not arquivos_jsonl:
        raise FileNotFoundError(f"Nenhum arquivo .jsonl encontrado em {dir_brutos}")

    for caminho_arquivo in arquivos_jsonl:
        with caminho_arquivo.open("r", encoding="utf-8") as arquivo:
            for linha in arquivo:
                linha = linha.strip()
                if not linha:
                    continue
                reg = json.loads(linha)
                id_fonte = reg["id_fonte"]

                if id_fonte not in estatisticas:
                    estatisticas[id_fonte] = {
                        "lidos": 0,
                        "tema": 0,
                        "idioma": 0,
                        "duplicados": 0,
                        "curtos": 0,
                        "salvos": 0,
                        "mascaras_portal": 0,
                    }
                est = estatisticas[id_fonte]
                est["lidos"] += 1

                url_norm = normalizar_url(reg.get("url", ""))
                caminho_url = urlparse(url_norm).path.lower()
                if segmentos_excluidos and any(seg in caminho_url for seg in segmentos_excluidos):
                    est["tema"] += 1
                    continue

                if url_norm in urls_vistas:
                    est["duplicados"] += 1
                    continue

                padroes = padroes_por_fonte.get(id_fonte, [])
                autor = reg.get("autor", "")

                titulo_norm = normalizar_unicode_e_espacos(reg.get("titulo", ""))
                texto_norm = normalizar_unicode_e_espacos(reg.get("texto_bruto", ""))

                if detectar_idioma_texto(texto_norm) != "pt":
                    est["idioma"] += 1
                    continue

                titulo_limpo, m_titulo = mascarar_texto(titulo_norm, padroes, autor)
                texto_limpo, m_texto = mascarar_texto(texto_norm, padroes, autor)

                qtd_palavras_limpas = len(texto_limpo.split())
                if qtd_palavras_limpas < minimo_palavras:
                    est["curtos"] += 1
                    continue

                hash_texto = gerar_hash_conteudo(texto_limpo)
                if hash_texto in hashes_vistos:
                    est["duplicados"] += 1
                    continue

                urls_vistas.add(url_norm)
                hashes_vistos.add(hash_texto)

                texto_completo = f"{titulo_limpo}\n\n{texto_limpo}" if titulo_limpo else texto_limpo

                eh_opiniao = bool(reg.get("eh_opiniao", False))
                dados_fonte = mapa_fontes.get(id_fonte)
                if dados_fonte is not None:
                    direcao_rotulo, intensidade_rotulo = calcular_rotulos_por_fonte(
                        dados_fonte, eh_opiniao, bonus_opiniao
                    )
                else:
                    # Fonte ausente do fontes.yaml: preserva os rotulos do .jsonl bruto
                    direcao_rotulo = float(reg["direcao_rotulo"])
                    intensidade_rotulo = float(reg["intensidade_rotulo"])

                registros_limpos.append(
                    {
                        "id_artigo": hash_texto[:16],
                        "url": url_norm,
                        "id_fonte": id_fonte,
                        "nome_fonte": reg.get("nome_fonte", ""),
                        "grupo_divisao": reg.get("grupo_divisao", ""),
                        "espectro": reg.get("espectro", ""),
                        "origem_descoberta": reg.get("origem_descoberta", ""),
                        "data_publicacao": reg.get("data_publicacao", ""),
                        "eh_opiniao": eh_opiniao,
                        "titulo_limpo": titulo_limpo,
                        "texto_limpo": texto_limpo,
                        "texto_completo": texto_completo,
                        "qtd_palavras_brutas": int(reg.get("qtd_palavras", 0)),
                        "qtd_palavras_limpas": qtd_palavras_limpas,
                        "mascaras_portal": m_titulo + m_texto,
                        "direcao_rotulo": direcao_rotulo,
                        "intensidade_rotulo": intensidade_rotulo,
                    }
                )
                est["salvos"] += 1
                est["mascaras_portal"] += m_titulo + m_texto

    df = pd.DataFrame(registros_limpos)
    caminho_saida = dir_intermediarios / "noticias_limpas.parquet"
    df.to_parquet(caminho_saida, index=False)

    print(f"\nArquivo salvo em: {caminho_saida} ({len(df)} artigos validos)\n")
    print(
        f"{'Fonte':<18} | {'Lidos':<5} | {'Tema':<4} | {'Idiom':<5} | {'Duplic':<6} | "
        f"{'Curtos':<6} | {'Salvos':<6} | {'Mascaras'}"
    )
    print("-" * 88)
    for id_fonte in sorted(estatisticas.keys()):
        e = estatisticas[id_fonte]
        print(
            f"{id_fonte:<18} | {e['lidos']:<5} | {e['tema']:<4} | {e['idioma']:<5} | "
            f"{e['duplicados']:<6} | {e['curtos']:<6} | {e['salvos']:<6} | "
            f"{e['mascaras_portal']}"
        )

    if inspecionar and not df.empty:
        print("\n=== AMOSTRA DE AUDITORIA (inicio e fim de 1 artigo por fonte) ===")
        for id_fonte, grupo in df.groupby("id_fonte"):
            amostra = grupo.iloc[0]
            corpo = amostra["texto_limpo"]
            inicio = corpo[:220].replace("\n", " ")
            fim = corpo[-220:].replace("\n", " ")
            print(f"\n[{id_fonte}] Titulo: {amostra['titulo_limpo']}")
            print(f"  INICIO: {inicio}...")
            print(f"  FIM   : ...{fim}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Limpa, filtra idioma, mascara identidade de portais e deduplica noticias brutas."
    )
    parser.add_argument(
        "--inspecionar",
        action="store_true",
        help="Imprime inicio e fim de 1 artigo limpo por fonte para auditoria visual.",
    )
    args = parser.parse_args()
    limpar_todos_artigos(inspecionar=args.inspecionar)