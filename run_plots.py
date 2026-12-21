import os

from config import CACHE_DIR
from src.visualization import (
    carregar_cache,
    plotar_densidade_pausas,
    plotar_f0,
    plotar_pausas_asc_desc,
    plotar_std_f0,
)

def main():
    X_pausa_f1, X_asc_f1, X_desc_f1, X_f0_f1, y_f1, sexos_f1 = carregar_cache(
        os.path.join(CACHE_DIR, "cache_definitivo_fase1.pkl")
    )
    X_pausa_asma, X_asc_asma, X_desc_asma, X_f0_asma, y_asma, sexos_asma = carregar_cache(
        os.path.join(CACHE_DIR, "cache_definitivo_asma.pkl")
    )
    X_pausa_f2, X_asc_f2, X_desc_f2, X_f0_f2, y_f2, sexos_f2 = carregar_cache(
        os.path.join(CACHE_DIR, "cache_definitivo_fase2.pkl")
    )
    X_pausa_ctrl, _, _, _, y_ctrl, _ = carregar_cache(
        os.path.join(CACHE_DIR, "cache_definitivo_controles.pkl")
    )

    classes_bin = {0: "Controles", 1: "Pacientes"}
    classes_asma = {1: "Asma (ASMA)", 0: "Controle (CTRL)", 2: "Insuf. Resp. (IR)"}
    cores_asma = ["darkcyan", "deeppink", "red"]

    plotar_densidade_pausas(X_pausa_f1, y_f1, classes_bin, "Probabilidade de Pausas - Primeira Fase")
    plotar_densidade_pausas(X_pausa_asma, y_asma, classes_asma, "Probabilidade de Pausas - ASMA/IR", cores=cores_asma)
    plotar_densidade_pausas(X_pausa_f2, y_f2, classes_bin, "Probabilidade de Pausas - Segunda Fase", cores=["purple", "green"])
    plotar_densidade_pausas(X_pausa_ctrl, y_ctrl, {0: "Controles (Total)"}, "Probabilidade de Pausas - Controles Totais", cores=["blue"])

    plotar_pausas_asc_desc(X_asc_f1, X_desc_f1, y_f1, classes_bin, "Pausas Ascendentes vs. Descendentes - Primeira Fase")
    plotar_pausas_asc_desc(X_asc_asma, X_desc_asma, y_asma, {0: "Controle (CTRL)", 1: "Asma (ASMA)", 2: "Insuf. Resp. (IR)"}, "Pausas Ascendentes vs. Descendentes - ASMA/IR")
    plotar_pausas_asc_desc(X_asc_f2, X_desc_f2, y_f2, classes_bin, "Pausas Ascendentes vs. Descendentes - Segunda Fase")

    plotar_f0(X_f0_f1, y_f1, sexos_f1, classes_bin, "F0 Média - Primeira Fase", num_partes=25)
    plotar_f0(X_f0_asma, y_asma, sexos_asma, classes_asma, "F0 Média - ASMA/IR", cores=cores_asma, num_partes=25)
    plotar_f0(X_f0_f2, y_f2, sexos_f2, classes_bin, "F0 Média - Segunda Fase", cores=["purple", "green"], num_partes=25, separar_sexo=False)

    plotar_std_f0(X_f0_f1, y_f1, sexos_f1, classes_bin, "Desvio Padrão da F0 - Primeira Fase", num_partes=10)
    plotar_std_f0(X_f0_asma, y_asma, sexos_asma, classes_asma, "Desvio Padrão da F0 - ASMA/IR", cores=cores_asma, num_partes=10)
    plotar_std_f0(X_f0_f2, y_f2, sexos_f2, classes_bin, "Desvio Padrão da F0 - Segunda Fase", cores=["purple", "green"], num_partes=10, separar_sexo=False)


if __name__ == "__main__":
    main()
