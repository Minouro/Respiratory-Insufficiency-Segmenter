import librosa
import numpy as np
import scipy.signal


def remove_dc(y):
    return y - np.mean(y)


def calcular_energia_db(y, sr, window_size, max_dynamic_range):
    potencia = np.power(y, 2)
    janela = np.ones(window_size) / float(window_size)
    convolucao = np.convolve(potencia, janela)

    edB = 10 * np.log10(convolucao, where=convolucao > 0)
    edB = edB[window_size // 2 : -window_size // 2 + 1]

    meio_segundo = sr // 2
    if len(edB) > sr:
        miolo = edB[meio_segundo:-meio_segundo]
        edB_max = np.max(miolo)
        edB_min = np.min(miolo)
    elif len(edB) > 0:
        edB_max = np.max(edB)
        edB_min = np.min(edB)
    else:
        edB_max = 0.0
        edB_min = 0.0

    piso = max(edB_min, edB_max - max_dynamic_range)
    return np.maximum(edB, piso)


def filtro_maioria(mascara, window_size):
    saida = np.zeros_like(mascara, dtype=bool)
    pad_inicio = np.zeros(window_size // 2)
    pad_fim = np.zeros(window_size // 2 + 1)
    y_pad = np.concatenate((pad_inicio, mascara, pad_fim))

    votos = 0
    for i in range(window_size + 1):
        if y_pad[i]:
            votos += 1
        else:
            votos -= 1

    for i in range(len(saida)):
        saida[i] = votos > 0

        if y_pad[i]:
            votos -= 1
        else:
            votos += 1

        idx_novo = min(i + window_size + 1, len(y_pad) - 1)
        if y_pad[idx_novo]:
            votos += 1
        else:
            votos -= 1

    return saida


def criar_filtro_suavizacao(n_grad_freq, n_grad_time):
    subida_f = np.linspace(0, 1, n_grad_freq + 1, endpoint=False)
    descida_f = np.linspace(1, 0, n_grad_freq + 2)
    eixo_f = np.concatenate([subida_f, descida_f])[1:-1]

    subida_t = np.linspace(0, 1, n_grad_time + 1, endpoint=False)
    descida_t = np.linspace(1, 0, n_grad_time + 2)
    eixo_t = np.concatenate([subida_t, descida_t])[1:-1]

    filtro = np.outer(eixo_f, eixo_t)
    return filtro / np.sum(filtro)


def reduzir_ruido(audio, ruido, n_fft=2048, hop_length=512, n_std_thresh=1.5):
    ruido_stft = librosa.stft(y=ruido, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    ruido_db = librosa.amplitude_to_db(np.abs(ruido_stft), ref=1.0, amin=1e-20, top_db=80.0)
    limiar_ruido = np.mean(ruido_db, axis=1) + np.std(ruido_db, axis=1) * n_std_thresh

    tamanho_original = len(audio)
    audio_pad = np.pad(audio, [0, hop_length], mode="constant")
    sinal_stft = librosa.stft(y=audio_pad, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    sinal_db = librosa.amplitude_to_db(np.abs(sinal_stft), ref=1.0, amin=1e-20, top_db=80.0)

    abaixo_do_limiar = sinal_db < limiar_ruido[:, None]
    filtro = criar_filtro_suavizacao(n_grad_freq=4, n_grad_time=8)
    mascara = scipy.signal.fftconvolve(abaixo_do_limiar, filtro, mode="same")

    recuperado = librosa.istft(sinal_stft * (1 - mascara), hop_length=hop_length, win_length=n_fft)
    return librosa.util.fix_length(recuperado, size=tamanho_original)


def limpar_audio(y, sr):
    y = remove_dc(y)
    edB = calcular_energia_db(y, sr, int(0.05 * sr), max_dynamic_range=50)

    limiar = np.nanmin(edB) + 0.1 * (np.nanmax(edB) - np.nanmin(edB))
    tem_fala = filtro_maioria(edB > limiar, int(0.1 * sr))
    trecho_ruido = y[~tem_fala]

    if not trecho_ruido.any():
        return y

    return reduzir_ruido(y, trecho_ruido)
