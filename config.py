CACHE_DIR = "caches"

NUM_PARTS = 100
F0_MIN = 50
F0_MAX = 450
JANELA_PRE_PAUSA_S = 0.35  # Janela antes da pausa (em segundos) para medir a inclinação de F0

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