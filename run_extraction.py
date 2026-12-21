import os
import pandas as pd

from config import CACHE_DIR
from src.pipeline import (
    processar_extracao_apenas_textgrids,
    processar_extracao_completa,
)
from src.utils import ler_csv_seguro


def extrair_tipo_asma(nome_coleta):
    texto = str(nome_coleta).strip().upper()
    if texto.startswith("ASMA"):
        return "ASMA"
    if texto.startswith("CTRL"):
        return "CTRL"
    if texto.startswith("IR"):
        return "IR"
    return "DESCONHECIDO"


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)

    df_train = ler_csv_seguro("metadata_train.csv")
    df_eval = ler_csv_seguro("metadata_eval.csv")
    df_test = ler_csv_seguro("metadata_test.csv")
    df_f1 = pd.concat([df_train, df_eval, df_test], ignore_index=True)

    processar_extracao_completa(
        df=df_f1,
        pasta_audios="audios_fase_1",
        pasta_textgrids="textgrids_fase_1_PYIN",
        col_id="file_path",
        col_label="class",
        col_sexo="sexo",
        map_labels={"0": 0, "0.0": 0, "CONTROLE": 0, "CTRL": 0, "1": 1, "1.0": 1, "PACIENTE": 1},
        titulo="Fase 1",
        arquivo_cache=os.path.join(CACHE_DIR, "cache_definitivo_fase1.pkl"),
    )

    df_asma = ler_csv_seguro("df_asma_ir.csv")
    df_asma["TIPO_EXTRAIDO"] = df_asma["coleta_frase"].apply(extrair_tipo_asma)

    processar_extracao_completa(
        df=df_asma,
        pasta_audios="audios_asma",
        pasta_textgrids="textgrids_asma_atualizado",
        col_id="coleta_frase",
        col_label="TIPO_EXTRAIDO",
        col_sexo="nome_sexo",
        map_labels={"CTRL": 0, "ASMA": 1, "IR": 2},
        titulo="Asma / IR",
        arquivo_cache=os.path.join(CACHE_DIR, "cache_definitivo_asma.pkl"),
    )

    df_f2 = ler_csv_seguro("df_segunda_fase.csv")

    processar_extracao_completa(
        df=df_f2,
        pasta_audios="audios_fase_2",
        pasta_textgrids="textgrids_fase_2_atualizado",
        col_id="FRASE",
        col_label="TIPO",
        col_sexo="SEXO",
        map_labels={"CONTROLE": 0, "PACIENTE": 1},
        titulo="Segunda Fase",
        arquivo_cache=os.path.join(CACHE_DIR, "cache_definitivo_fase2.pkl"),
    )

    df_controles = ler_csv_seguro("proj12.csv")

    processar_extracao_apenas_textgrids(
        df=df_controles,
        pasta_textgrids="textgrids_controles",
        col_id="strFilename",
        col_sexo="sexo",
        titulo="Controles Totais (Apenas Pausas)",
        arquivo_cache=os.path.join(CACHE_DIR, "cache_definitivo_controles.pkl"),
    )


if __name__ == "__main__":
    main()
