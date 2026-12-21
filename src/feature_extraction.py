import librosa
import numpy as np
from config import F0_MAX, F0_MIN, JANELA_PRE_PAUSA_S


def extrair_f0_pyin(y, sr):
    f0_hz, _, _ = librosa.pyin(
        y,
        fmin=F0_MIN,
        fmax=F0_MAX,
        sr=sr,
        frame_length=2048,
        hop_length=256,
    )
    tempos = librosa.times_like(f0_hz, sr=sr, hop_length=256)

    valores_validos = f0_hz[~np.isnan(f0_hz)]
    if len(valores_validos) > 0:
        mediana = np.median(valores_validos)
        f0_semitons = 12 * np.log2(f0_hz / mediana)
    else:
        f0_semitons = np.full_like(f0_hz, np.nan)

    return f0_hz, f0_semitons, tempos


def agrupar_f0_em_partes(f0_hz, tempos, inicio, fim, num_parts):
    vetor_f0 = np.full(num_parts, np.nan)
    bordas = np.linspace(inicio, fim, num_parts + 1)

    for i in range(num_parts):
        dentro_do_bin = (tempos >= bordas[i]) & (tempos < bordas[i + 1])
        valores = f0_hz[dentro_do_bin]
        valores = valores[~np.isnan(valores)]

        if len(valores) > 0:
            vetor_f0[i] = np.mean(valores)

    return vetor_f0


def extrair_pausas_simples(tg, inicio, fim, num_parts):
    duracao = fim - inicio
    vetor = np.zeros(num_parts)

    if duracao <= 0:
        return vetor

    camada = tg.getFirst(tg[0].name)
    for intervalo in camada:
        if intervalo.mark != "pausa":
            continue
        if intervalo.maxTime <= inicio or intervalo.minTime >= fim:
            continue

        pos_ini = (intervalo.minTime - inicio) / duracao
        pos_fim = (intervalo.maxTime - inicio) / duracao

        idx_ini = max(0, min(num_parts - 1, int(pos_ini * num_parts)))
        idx_fim = max(0, min(num_parts, int(pos_fim * num_parts)))

        if idx_ini != idx_fim:
            vetor[idx_ini:idx_fim] = 1

    return vetor


def extrair_pausas_com_contorno(tg, inicio, fim, f0_semitons, tempos, num_parts):
    duracao = fim - inicio
    vetor_geral = np.zeros(num_parts)
    vetor_asc = np.zeros(num_parts)
    vetor_desc = np.zeros(num_parts)

    if duracao <= 0:
        return vetor_geral, vetor_asc, vetor_desc

    camada = tg.getFirst(tg[0].name)
    for intervalo in camada:
        if intervalo.mark != "pausa":
            continue
        if intervalo.maxTime <= inicio or intervalo.minTime >= fim:
            continue

        pos_ini = (intervalo.minTime - inicio) / duracao
        pos_fim = (intervalo.maxTime - inicio) / duracao

        idx_ini = max(0, min(num_parts - 1, int(pos_ini * num_parts)))
        idx_fim = max(0, min(num_parts, int(pos_fim * num_parts)))

        if idx_ini == idx_fim:
            continue

        vetor_geral[idx_ini:idx_fim] = 1

        t_inicio_janela = max(inicio, intervalo.minTime - JANELA_PRE_PAUSA_S)
        t_fim_janela = intervalo.minTime

        mascara_janela = (
            (tempos >= t_inicio_janela)
            & (tempos <= t_fim_janela)
            & (~np.isnan(f0_semitons))
        )
        t_janela = tempos[mascara_janela]
        st_janela = f0_semitons[mascara_janela]

        if len(t_janela) >= 3:
            inclinacao = np.polyfit(t_janela, st_janela, 1)[0]
            if inclinacao >= 0:
                vetor_asc[idx_ini:idx_fim] = 1
            else:
                vetor_desc[idx_ini:idx_fim] = 1

    return vetor_geral, vetor_asc, vetor_desc
