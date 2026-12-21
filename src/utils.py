import glob
import os
import pandas as pd


def ler_csv_seguro(caminho):
    df = pd.read_csv(caminho, sep=",")
    if len(df.columns) == 1:
        df = pd.read_csv(caminho, sep=";")
    return df


def limpar_nome_arquivo(nome_bruto):
    texto = str(nome_bruto).strip()
    nome_base = os.path.basename(texto)
    sem_extensao = os.path.splitext(nome_base)[0]
    limpo = sem_extensao.replace(".v4gs", "")
    limpo = limpo.replace("%", "_")
    limpo = limpo.replace(" ", "_")
    return limpo.upper()


def mapear_arquivos_diretorio(pasta_raiz, extensao):
    if not pasta_raiz or not os.path.exists(pasta_raiz):
        return {}

    padrao_min = os.path.join(pasta_raiz, "**", f"*{extensao.lower()}")
    padrao_mai = os.path.join(pasta_raiz, "**", f"*{extensao.upper()}")

    caminhos = glob.glob(padrao_min, recursive=True)
    caminhos.extend(glob.glob(padrao_mai, recursive=True))
    caminhos_unicos = sorted(set(caminhos))

    mapa = {}
    for caminho in caminhos_unicos:
        chave = limpar_nome_arquivo(caminho)
        mapa[chave] = caminho

    return mapa


def buscar_por_chave(chave, dicionario):
    if chave in dicionario:
        return dicionario[chave]

    for nome, valor in dicionario.items():
        if nome.startswith(chave) or chave.startswith(nome):
            return valor

    return None


def normalizar_sexo(valor):
    sexo = str(valor).strip().upper()
    if sexo in ("F", "FEMININO", "FEMALE"):
        return "F"
    if sexo in ("M", "MASCULINO", "MALE"):
        return "M"
    return "ALL"
