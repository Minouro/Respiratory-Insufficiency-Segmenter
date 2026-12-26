import os

CACHE_DIR = "caches"
RESULTS_DIR = "resultados"

CACHE_FASE1 = os.path.join(CACHE_DIR, "cache_definitivo_fase1.pkl")
CACHE_FASE2 = os.path.join(CACHE_DIR, "cache_definitivo_fase2.pkl")
CACHE_ASMA = os.path.join(CACHE_DIR, "cache_definitivo_asma.pkl")

NUM_PARTS = 100
F0_MIN = 50
F0_MAX = 450
JANELA_PRE_PAUSA_S = 0.35

FEATURES_ALVO = {
    'Loudness_sma3': 'Intensidade (Loudness)',
    'HNRdBACF_sma3nz': 'Harmônico-Ruído (HNR)',
    'jitterLocal_sma3nz': 'Jitter',
    'shimmerLocaldB_sma3nz': 'Shimmer',
    'spectralFlux_sma3': 'Fluxo Espectral',
    'mfcc1_sma3': 'MFCC 1',
    'mfcc2_sma3': 'MFCC 2',
    'mfcc3_sma3': 'MFCC 3',
    'mfcc4_sma3': 'MFCC 4',
}