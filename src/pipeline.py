import os
import pickle
import warnings

import librosa
import numpy as np
import opensmile
import pandas as pd
from textgrid import TextGrid
from tqdm.auto import tqdm

from config import FEATURES_ALVO, NUM_PARTS
from src.audio_processing import limpar_audio
from src.feature_extraction import (
    agrupar_f0_em_partes,
    extrair_f0_pyin,
    extrair_pausas_com_contorno,
    extrair_pausas_simples,
)
from src.utils import (
    buscar_por_chave,
    limpar_nome_arquivo,
    mapear_arquivos_diretorio,
    normalizar_sexo,
)

warnings.filterwarnings("ignore")


def _montar_dicionario_csv(df, col_id):
    coluna_real = col_id if col_id in df.columns else "strFilename"
    dicionario = {}

    for _, linha in df.iterrows():
        valor_id = linha.get(coluna_real)
        if pd.notna(valor_id):
            chave = limpar_nome_arquivo(valor_id)
            dicionario[chave] = linha

    return dicionario


def _obter_limites_textgrid(tg):
    camada = tg.getFirst(tg[0].name)
    validos = []

    for intervalo in camada:
        marca = intervalo.mark.upper()
        if marca != "X" and marca != "":
            validos.append(intervalo)

    if not validos:
        return None, None

    return validos[0].minTime, validos[-1].maxTime


def _extrair_smile_agrupado(smile, audio_cortado, sr, num_parts):
    duracao = len(audio_cortado) / sr
    df_smile = smile.process_signal(audio_cortado, sr)

    tempos = df_smile.index.get_level_values("start").total_seconds().to_numpy()
    valores = df_smile.to_numpy()
    colunas = df_smile.columns.tolist()

    bordas = np.linspace(0, duracao, num_parts + 1)
    matriz_agrupada = np.zeros((num_parts, len(colunas)))

    for i in range(num_parts):
        frames = valores[(tempos >= bordas[i]) & (tempos < bordas[i + 1])]
        if len(frames) > 0:
            matriz_agrupada[i] = np.mean(frames, axis=0)

    return pd.DataFrame(matriz_agrupada, columns=colunas)


def processar_extracao_completa(
    df, pasta_audios, pasta_textgrids, col_id, col_label, col_sexo, map_labels, titulo, arquivo_cache
):
    if os.path.exists(arquivo_cache):
        print(f"[{titulo}] Cache '{arquivo_cache}' já existe. Pulando extração.")
        return

    pasta_cache = os.path.dirname(arquivo_cache)
    if pasta_cache:
        os.makedirs(pasta_cache, exist_ok=True)

    print(f"[{titulo}] Iniciando extração (Pausas Asc/Desc + openSMILE + pYIN)...")

    mapa_tg = mapear_arquivos_diretorio(pasta_textgrids, ".textgrid")
    mapa_aud = mapear_arquivos_diretorio(pasta_audios, ".wav")
    mapa_csv = _montar_dicionario_csv(df, col_id)

    itens_validos = []
    for nome_chave in sorted(mapa_tg.keys()):
        caminho_tg = mapa_tg[nome_chave]
        linha = buscar_por_chave(nome_chave, mapa_csv)
        if linha is None:
            continue

        caminho_wav = buscar_por_chave(nome_chave, mapa_aud)
        if caminho_wav is None:
            continue

        texto_classe = str(linha.get(col_label)).strip().upper()
        classe_int = map_labels.get(texto_classe)
        if classe_int is None:
            continue

        if col_sexo and col_sexo in linha:
            sexo = normalizar_sexo(linha.get(col_sexo))
        else:
            sexo = "ALL"

        itens_validos.append((caminho_tg, caminho_wav, classe_int, sexo))

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )

    lista_pausa = []
    lista_pausa_asc = []
    lista_pausa_desc = []
    lista_smile = []
    lista_f0 = []
    lista_classes = []
    lista_sexos = []

    for caminho_tg, caminho_wav, classe, sexo in tqdm(itens_validos, desc=f"Extraindo ({titulo})"):
        try:
            tg = TextGrid.fromFile(caminho_tg)
            inicio, fim = _obter_limites_textgrid(tg)
            if inicio is None:
                continue

            y_bruto, sr = librosa.load(caminho_wav, sr=None)
            y_limpo = limpar_audio(y_bruto, sr)
            y_cortado, _ = librosa.effects.trim(y_limpo, top_db=30)
            if len(y_cortado) == 0:
                continue

            df_smile_agrupado = _extrair_smile_agrupado(smile, y_cortado, sr, NUM_PARTS)
            f0_hz, f0_semitons, tempos_f0 = extrair_f0_pyin(y_limpo, sr)

            p_geral, p_asc, p_desc = extrair_pausas_com_contorno(
                tg, inicio, fim, f0_semitons, tempos_f0, NUM_PARTS
            )
            vetor_f0 = agrupar_f0_em_partes(f0_hz, tempos_f0, inicio, fim, NUM_PARTS)

            lista_pausa.append(p_geral)
            lista_pausa_asc.append(p_asc)
            lista_pausa_desc.append(p_desc)
            lista_smile.append(df_smile_agrupado)
            lista_f0.append(vetor_f0)
            lista_classes.append(classe)
            lista_sexos.append(sexo)
        except Exception:
            continue

    dict_smile = {}
    if len(lista_smile) > 0:
        colunas_disponiveis = lista_smile[0].columns
        for col in FEATURES_ALVO:
            if col in colunas_disponiveis:
                valores_coluna = []
                for df_item in lista_smile:
                    valores_coluna.append(df_item[col].values)
                dict_smile[col] = np.array(valores_coluna)

    dados_finais = {
        "X_pausa": np.array(lista_pausa),
        "X_pausa_asc": np.array(lista_pausa_asc),
        "X_pausa_desc": np.array(lista_pausa_desc),
        "X_smile": dict_smile,
        "X_f0": np.array(lista_f0),
        "y_puro": np.array(lista_classes),
        "sexos_puro": np.array(lista_sexos),
    }

    with open(arquivo_cache, "wb") as f:
        pickle.dump(dados_finais, f)

    print(f"[{titulo}] Cache salvo em '{arquivo_cache}' ({len(lista_classes)} áudios).\n")


def processar_extracao_apenas_textgrids(
    df, pasta_textgrids, col_id, col_sexo, titulo, arquivo_cache
):
    if os.path.exists(arquivo_cache):
        print(f"[{titulo}] Cache '{arquivo_cache}' já existe. Pulando extração.")
        return

    pasta_cache = os.path.dirname(arquivo_cache)
    if pasta_cache:
        os.makedirs(pasta_cache, exist_ok=True)

    print(f"[{titulo}] Iniciando extração apenas de TextGrids...")

    mapa_tg = mapear_arquivos_diretorio(pasta_textgrids, ".textgrid")
    mapa_csv = _montar_dicionario_csv(df, col_id)

    itens_validos = []
    for nome_chave in sorted(mapa_tg.keys()):
        caminho_tg = mapa_tg[nome_chave]
        linha = buscar_por_chave(nome_chave, mapa_csv)
        if linha is None:
            continue

        if col_sexo and col_sexo in linha:
            sexo = normalizar_sexo(linha.get(col_sexo))
        else:
            sexo = "ALL"

        itens_validos.append((caminho_tg, 0, sexo))

    lista_pausa = []
    lista_f0 = []
    lista_classes = []
    lista_sexos = []

    for caminho_tg, classe, sexo in tqdm(itens_validos, desc=f"Extraindo ({titulo})"):
        try:
            tg = TextGrid.fromFile(caminho_tg)
            inicio, fim = _obter_limites_textgrid(tg)
            if inicio is None:
                continue

            vetor_pausa = extrair_pausas_simples(tg, inicio, fim, NUM_PARTS)
            lista_pausa.append(vetor_pausa)
            lista_f0.append(np.full(NUM_PARTS, np.nan))
            lista_classes.append(classe)
            lista_sexos.append(sexo)
        except Exception:
            continue

    arr_pausa = np.array(lista_pausa)
    dict_smile = {}
    for col in FEATURES_ALVO:
        dict_smile[col] = np.zeros((len(lista_pausa), NUM_PARTS))

    dados_finais = {
        "X_pausa": arr_pausa,
        "X_pausa_asc": np.zeros_like(arr_pausa),
        "X_pausa_desc": np.zeros_like(arr_pausa),
        "X_smile": dict_smile,
        "X_f0": np.array(lista_f0),
        "y_puro": np.array(lista_classes),
        "sexos_puro": np.array(lista_sexos),
    }

    with open(arquivo_cache, "wb") as f:
        pickle.dump(dados_finais, f)

    print(f"[{titulo}] Cache salvo em '{arquivo_cache}' ({len(lista_classes)} arquivos).\n")