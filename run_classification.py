from config import CACHE_ASMA, CACHE_FASE1, CACHE_FASE2, FEATURES_ALVO, RESULTS_DIR
from src.classification import exportar_resultados, montar_bases, treinar_e_avaliar

ROTINAS = [
    ("PAUSAS", "PAUSA", "pausas"),
    ("PAUSAS ASC", "PAUSA_ASC", "pausas_asc"),
    ("PAUSAS DESC", "PAUSA_DESC", "pausas_desc"),
    ("F0", "F0", "f0"),
] + [
    (f"OPENSMILE - {nome_legivel}", col, f"opensmile_{col}")
    for col, nome_legivel in FEATURES_ALVO.items()
]


def main():
    print("Carregando bases do Cache Definitivo...")
    db = montar_bases(CACHE_FASE1, CACHE_ASMA, CACHE_FASE2)

    for i, (nome, modo, sufixo) in enumerate(ROTINAS, 1):
        print(f"\n{i}/{len(ROTINAS)} - Treinando {nome}...")
        df_res = (
            treinar_e_avaliar(db, nome, modo_treino=modo)
            .sort_values(by="Teste_VOTING", ascending=False)
            .reset_index(drop=True)
        )
        exportar_resultados(df_res, sufixo, pasta_saida=RESULTS_DIR)

    print(f"\nConcluído. Arquivos salvos em '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()
