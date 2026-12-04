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

# Padroes comuns de linhas de ruido em portais jornalisticos brasileiros
PADROES_LINHA_RUIDO = [
    r"^\s*(leia tamb[eé]m|veja tamb[eé]m|saiba mais|confira tamb[eé]m|assista|ou[cç]a)\b.*$",
    r"^\s*(siga|acompanhe|inscreva-se|receba|entre no grupo|fa[cç]a parte)\b.*(whatsapp|telegram|youtube|instagram|canal|newsletter|not[ií]cias).*$",
    r"^\s*(baixe|dispon[ií]vel|acesse)\b.*(app store|google play|play store|aplicativo|app)\b.*$",
    r"^\s*(apoie|contribua|assine|torne-se assinante|fa[cç]a uma assinatura)\b.*$",
    r"^\s*.*jornalismo (independente|de qualidade|que importa).*$",
    r"^\s*(ou[cç]a|assista)\s+(ao|o|a)\s+(epis[oó]dio|v[ií]deo|podcast|programa)\b.*$",
    r"^\s*(compartilhe|publique|imprima|comente|denuncie erro)\b.*$",
    r"^\s*(foto|fotos|cr[eé]dito|cr[eé]ditos|imagem|reprodu[cç][aã]o|arte)\s*[:/-].*$",
    r"^\s*(por|da|de)\s+(reda[cç][aã]o|ag[eê]ncia|reportagem)\b.*$",
    r"^\s*(publicado|atualizado|editado|edi[cç][aã]o)\s+(em|por|:).*$",
    r"^\s*\*?\s*com informa[cç][oõ]es\s+(da|do|de)\b.*$",
    r"^\s*todos os direitos reservados.*$",
]
REGEX_LINHAS_RUIDO = [re.compile(p, re.IGNORECASE) for p in PADROES_LINHA_RUIDO]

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
        # Remove linhas curtas que batem com padroes de rodape/chamada
        if len(linha_limpa) <= 200 and any(r.match(linha_limpa) for r in REGEX_LINHAS_RUIDO):
            continue
        linhas_validas.append(linha_limpa)

    texto_final = "\n".join(linhas_validas)
    texto_final = REGEX_QUEBRAS.sub("\n\n", texto_final).strip()
    return texto_final


def compilar_regex_termos(termos: list[str]) -> list[re.Pattern]:
    # Ordena do termo mais longo para o mais curto para evitar substituicoes parciais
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

    # Evita repeticoes consecutivas como "[PORTAL] [PORTAL]"
    resultado = re.sub(r"(\[PORTAL\]\s*){2,}", "[PORTAL] ", resultado)
    resultado = re.sub(r"(\[AUTOR\]\s*){2,}", "[AUTOR] ", resultado)
    return resultado.strip(), total_mascaras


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
                        "fora_tema": 0,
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
                    est["fora_tema"] += 1
                    continue

                if url_norm in urls_vistas:
                    est["duplicados"] += 1
                    continue

                padroes = padroes_por_fonte.get(id_fonte, [])
                autor = reg.get("autor", "")

                titulo_norm = normalizar_unicode_e_espacos(reg.get("titulo", ""))
                texto_norm = normalizar_unicode_e_espacos(reg.get("texto_bruto", ""))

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
                        "eh_opiniao": bool(reg.get("eh_opiniao", False)),
                        "titulo_limpo": titulo_limpo,
                        "texto_limpo": texto_limpo,
                        "texto_completo": texto_completo,
                        "qtd_palavras_brutas": int(reg.get("qtd_palavras", 0)),
                        "qtd_palavras_limpas": qtd_palavras_limpas,
                        "mascaras_portal": m_titulo + m_texto,
                        "direcao_rotulo": float(reg["direcao_rotulo"]),
                        "intensidade_rotulo": float(reg["intensidade_rotulo"]),
                    }
                )
                est["salvos"] += 1
                est["mascaras_portal"] += m_titulo + m_texto

    df = pd.DataFrame(registros_limpos)
    caminho_saida = dir_intermediarios / "noticias_limpas.parquet"
    df.to_parquet(caminho_saida, index=False)

    print(f"\nArquivo salvo em: {caminho_saida} ({len(df)} artigos validos)\n")
    print(
        f"{'Fonte':<18} | {'Lidos':<5} | {'Tema':<5} | {'Duplic':<6} | "
        f"{'Curtos':<6} | {'Salvos':<6} | {'Mascaras [PORTAL]'}"
    )
    print("-" * 84)
    for id_fonte in sorted(estatisticas.keys()):
        e = estatisticas[id_fonte]
        print(
            f"{id_fonte:<18} | {e['lidos']:<5} | {e['fora_tema']:<5} | "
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
        description="Limpa, mascara identidade de portais e deduplica noticias brutas."
    )
    parser.add_argument(
        "--inspecionar",
        action="store_true",
        help="Imprime inicio e fim de 1 artigo limpo por fonte para auditoria visual.",
    )
    args = parser.parse_args()
    limpar_todos_artigos(inspecionar=args.inspecionar)