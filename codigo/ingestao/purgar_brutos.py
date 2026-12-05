import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from urllib.parse import urlparse

from codigo.ingestao.coletar_noticias import (
    CAMINHO_FONTES,
    CAMINHO_TREINO,
    artigo_dentro_da_janela,
    calcular_data_corte,
    carregar_yaml,
    contem_frase_descarte,
    normalizar_url,
)
from codigo.preprocessamento.limpar_noticias import detectar_idioma_texto


def converter_data_minima(data_minima: str) -> datetime:
    """Converte uma data YYYY-MM-DD para o mesmo tipo de calcular_data_corte.

    Usa timezone UTC para que a comparacao em artigo_dentro_da_janela
    (que interpreta a data do artigo como UTC) funcione de forma identica.
    """
    return datetime.strptime(data_minima.strip()[:10], "%Y-%m-%d").replace(
        tzinfo=timezone.utc
    )


def purgar_brutos(fonte: str | None = None, data_minima: str | None = None) -> None:
    cfg_fontes = carregar_yaml(CAMINHO_FONTES)
    cfg_treino = carregar_yaml(CAMINHO_TREINO)

    dir_brutos = Path(cfg_treino["dados"]["diretorio_brutos"])
    dir_backup = dir_brutos / "backup_anterior"
    dir_backup.mkdir(parents=True, exist_ok=True)

    cfg_coleta = cfg_fontes["coleta"]
    meta = int(cfg_coleta["maximo_artigos_por_fonte"])
    janela_dias = int(cfg_coleta.get("janela_maxima_dias", 365))
    if data_minima:
        data_corte = converter_data_minima(data_minima)
        descricao_corte = f"Data de corte (--data-minima): {data_corte.strftime('%Y-%m-%d')}"
    else:
        data_corte = calcular_data_corte(janela_dias)
        descricao_corte = (
            f"Data de corte (hoje - {janela_dias} dias): {data_corte.strftime('%Y-%m-%d')}"
        )
    segmentos_excluidos = [s.lower() for s in cfg_coleta.get("segmentos_url_excluidos", [])]
    frases_descarte = [f.lower() for f in cfg_coleta.get("frases_descarte_artigo", [])]

    print(descricao_corte)
    if fonte:
        print(f"Fonte alvo (--fonte): {fonte} (as demais fontes nao sao tocadas)")
    print(f"Backup de seguranca salvo em: {dir_backup}\n")

    if fonte:
        caminho_alvo = dir_brutos / f"{fonte}.jsonl"
        if not caminho_alvo.exists():
            print(
                f"Aviso: arquivo da fonte '{fonte}' nao encontrado em "
                f"{caminho_alvo}. Nada a purgar."
            )
            return
        arquivos_jsonl = [caminho_alvo]
    else:
        arquivos_jsonl = sorted(dir_brutos.glob("*.jsonl"))

    print(
        f"{'Fonte':<16} | {'Antes':<5} | {'Antigo':<6} | {'Idiom':<5} | "
        f"{'Tema/R':<6} | {'Duplic':<6} | {'Mantid':<6} | {'Faltam'}"
    )
    print("-" * 82)

    for caminho_jsonl in arquivos_jsonl:
        id_fonte = caminho_jsonl.stem
        shutil.copy2(caminho_jsonl, dir_backup / caminho_jsonl.name)

        mantidos = []
        urls_vistas = set()
        cont = {"antes": 0, "antigo": 0, "idioma": 0, "tema_ruido": 0, "duplic": 0}

        with caminho_jsonl.open("r", encoding="utf-8") as arquivo:
            for linha in arquivo:
                linha = linha.strip()
                if not linha:
                    continue
                cont["antes"] += 1
                reg = json.loads(linha)

                url_norm = normalizar_url(reg.get("url", ""))
                if url_norm in urls_vistas:
                    cont["duplic"] += 1
                    continue

                caminho_url = urlparse(url_norm).path.lower()
                texto = reg.get("texto_bruto", "")

                if segmentos_excluidos and any(seg in caminho_url for seg in segmentos_excluidos):
                    cont["tema_ruido"] += 1
                    continue

                if contem_frase_descarte(texto, frases_descarte):
                    cont["tema_ruido"] += 1
                    continue

                if not artigo_dentro_da_janela(reg.get("data_publicacao", ""), data_corte):
                    cont["antigo"] += 1
                    continue

                if detectar_idioma_texto(texto) != "pt":
                    cont["idioma"] += 1
                    continue

                reg["url"] = url_norm
                urls_vistas.add(url_norm)
                mantidos.append(reg)

        with caminho_jsonl.open("w", encoding="utf-8") as arquivo:
            for reg in mantidos:
                arquivo.write(json.dumps(reg, ensure_ascii=False) + "\n")

        faltam = max(0, meta - len(mantidos))
        print(
            f"{id_fonte:<16} | {cont['antes']:<5} | {cont['antigo']:<6} | "
            f"{cont['idioma']:<5} | {cont['tema_ruido']:<6} | {cont['duplic']:<6} | "
            f"{len(mantidos):<6} | {faltam}"
        )


if __name__ == "__main__":
    analisador = argparse.ArgumentParser(
        description=(
            "Reaplica os filtros de coleta sobre os JSONL brutos ja gravados, "
            "com backup automatico antes de regravar."
        )
    )
    analisador.add_argument(
        "--fonte",
        type=str,
        default=None,
        help=(
            "Processa apenas o arquivo <fonte>.jsonl, sem tocar nas demais "
            "fontes. Se omitido, processa todas as fontes."
        ),
    )
    analisador.add_argument(
        "--data-minima",
        type=str,
        default=None,
        help=(
            "Data de corte no formato YYYY-MM-DD. Quando informada, sobrescreve "
            "a janela padrao (hoje - janela_maxima_dias)."
        ),
    )
    args = analisador.parse_args()
    purgar_brutos(fonte=args.fonte, data_minima=args.data_minima)