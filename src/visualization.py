import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

CORES_PADRAO = ["blue", "orange", "darkcyan", "deeppink", "red", "purple", "green"]


def carregar_cache(arquivo_cache):
    if not os.path.exists(arquivo_cache):
        raise FileNotFoundError(f"O arquivo '{arquivo_cache}' não existe.")

    with open(arquivo_cache, "rb") as f:
        dados = pickle.load(f)

    X_pausa = dados["X_pausa"]
    X_pausa_asc = dados.get("X_pausa_asc", np.zeros_like(X_pausa))
    X_pausa_desc = dados.get("X_pausa_desc", np.zeros_like(X_pausa))
    X_f0 = dados["X_f0"]
    y_puro = dados["y_puro"]
    sexos_puro = dados["sexos_puro"]

    return X_pausa, X_pausa_asc, X_pausa_desc, X_f0, y_puro, sexos_puro


def _formatar_eixo(ax, titulo, ylabel, pos_legenda="upper right"):
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tempo Normalizado (%)", fontsize=12, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
    ax.set_title(titulo, fontsize=13, pad=10)
    ax.grid(True, which="major", axis="y", linestyle="--", alpha=0.5, color="gray")
    ax.legend(loc=pos_legenda, frameon=True, fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plotar_densidade_pausas(X, y, dic_classes, titulo, cores=None):
    if cores is None:
        cores = CORES_PADRAO

    plt.rcParams.update({"font.size": 12, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(10, 6))

    x_axis = np.linspace(0, 100, X.shape[1])
    maior_y = 0.0

    for idx, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
        vetores = X[y == lbl_val]
        if len(vetores) == 0:
            continue

        probabilidade = np.mean(vetores, axis=0)
        maior_y = max(maior_y, float(np.max(probabilidade)))

        cor = cores[idx % len(cores)]
        ax.plot(x_axis, probabilidade, label=f"{lbl_nome} (n={len(vetores)})", color=cor, linewidth=2.5)

    limite_y = max(min(1.0, maior_y * 1.2), 0.2)
    ax.set_ylim(0, limite_y)
    _formatar_eixo(ax, titulo, ylabel="Probabilidade de Pausa")

    plt.tight_layout()
    plt.show()


def plotar_pausas_asc_desc(X_asc, X_desc, y, dic_classes, titulo):
    plt.rcParams.update({"font.size": 12, "font.family": "serif"})
    num_classes = len(dic_classes)
    fig, axes = plt.subplots(1, num_classes, figsize=(6 * num_classes, 5), sharey=True)

    if num_classes == 1:
        axes = [axes]

    x_axis = np.linspace(0, 100, X_asc.shape[1])
    maior_y = 0.0

    for i, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
        ax = axes[i]
        mascara = y == lbl_val
        qtd = int(np.sum(mascara))

        if qtd > 0:
            prob_asc = np.mean(X_asc[mascara], axis=0)
            prob_desc = np.mean(X_desc[mascara], axis=0)
            maior_y = max(maior_y, float(np.max(prob_asc)), float(np.max(prob_desc)))

            ax.plot(x_axis, prob_asc, label="Ascendente (L*+H H%)", color="seagreen", linewidth=2.5)
            ax.plot(x_axis, prob_desc, label="Descendente (H+L* L%)", color="crimson", linewidth=2.5, linestyle="--")

        ylabel = "Probabilidade de Pausa" if i == 0 else None
        _formatar_eixo(ax, f"{lbl_nome} (n={qtd})", ylabel=ylabel)

    limite_y = max(min(1.0, maior_y * 1.25), 0.15)
    axes[0].set_ylim(0, limite_y)
    fig.suptitle(titulo, fontsize=15, y=1.03)

    plt.tight_layout()
    plt.show()


def _reduzir_resolucao_f0(X, num_partes, funcao_agregacao):
    X_limpo = np.where(X == 0, np.nan, X)
    if X_limpo.shape[1] <= num_partes:
        return X_limpo

    partes = np.array_split(X_limpo, num_partes, axis=1)
    colunas_reduzidas = []
    for parte in partes:
        colunas_reduzidas.append(funcao_agregacao(parte, axis=1))

    return np.stack(colunas_reduzidas, axis=1)


def plotar_f0(X, y, sexos, dic_classes, titulo, cores=None, num_partes=25, separar_sexo=True):
    if cores is None:
        cores = CORES_PADRAO

    plt.rcParams.update({"font.size": 12, "font.family": "serif"})
    X_plot = _reduzir_resolucao_f0(X, num_partes, np.nanmean)
    x_axis = np.linspace(0, 100, X_plot.shape[1])

    tem_sexo = ("M" in sexos) or ("F" in sexos)
    deve_separar = separar_sexo and tem_sexo

    if deve_separar:
        num_classes = len(dic_classes)
        fig, axes = plt.subplots(1, num_classes, figsize=(6 * num_classes, 6), sharey=True)
        if num_classes == 1:
            axes = [axes]

        maior_y = 0.0
        cores_sexo = {"M": "blue", "F": "deeppink"}
        nomes_sexo = {"M": "Homem", "F": "Mulher"}

        for i, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
            ax = axes[i]
            for sexo_id in ("M", "F"):
                vetores = X_plot[(y == lbl_val) & (sexos == sexo_id)]
                if len(vetores) == 0:
                    continue

                media = np.nanmean(vetores, axis=0)
                if not np.all(np.isnan(media)):
                    maior_y = max(maior_y, float(np.nanmax(media)))

                ax.plot(
                    x_axis,
                    media,
                    label=f"{nomes_sexo[sexo_id]} (n={len(vetores)})",
                    color=cores_sexo[sexo_id],
                    linewidth=2.5,
                )

            ylabel = "Frequência Fundamental Média (Hz)" if i == 0 else None
            _formatar_eixo(ax, lbl_nome, ylabel=ylabel, pos_legenda="lower right")

        axes[0].set_ylim(0, maior_y * 1.2 if maior_y > 0 else 100)
        fig.suptitle(titulo, fontsize=15, y=1.04)
        plt.tight_layout()
        plt.show()
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        maior_y = 0.0

        for idx, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
            vetores = X_plot[y == lbl_val]
            if len(vetores) == 0:
                continue

            media = np.nanmean(vetores, axis=0)
            if not np.all(np.isnan(media)):
                maior_y = max(maior_y, float(np.nanmax(media)))

            cor = cores[idx % len(cores)]
            ax.plot(x_axis, media, label=f"{lbl_nome} (n={len(vetores)})", color=cor, linewidth=2.5)

        ax.set_ylim(0, maior_y * 1.2 if maior_y > 0 else 100)
        _formatar_eixo(ax, titulo, ylabel="Frequência Fundamental Média (Hz)", pos_legenda="lower right")
        plt.tight_layout()
        plt.show()


def plotar_std_f0(X, y, sexos, dic_classes, titulo, cores=None, num_partes=10, separar_sexo=True):
    if cores is None:
        cores = CORES_PADRAO

    plt.rcParams.update({"font.size": 12, "font.family": "serif"})
    X_plot = _reduzir_resolucao_f0(X, num_partes, np.nanstd)
    x_axis = np.linspace(0, 100, X_plot.shape[1])

    tem_sexo = ("M" in sexos) or ("F" in sexos)
    deve_separar = separar_sexo and tem_sexo

    if deve_separar:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        maior_y = 0.0
        paineis = [("M", axes[0], "Homens"), ("F", axes[1], "Mulheres")]

        for i, (sexo_id, ax, subtitulo) in enumerate(paineis):
            for idx, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
                vetores = X_plot[(y == lbl_val) & (sexos == sexo_id)]
                if len(vetores) == 0:
                    continue

                media_std = np.nanmean(vetores, axis=0)
                if not np.all(np.isnan(media_std)):
                    maior_y = max(maior_y, float(np.nanmax(media_std)))

                cor = cores[idx % len(cores)]
                ax.plot(x_axis, media_std, label=f"{lbl_nome} (n={len(vetores)})", color=cor, linewidth=2.5)

            ylabel = "Média da Flutuação da F0 (Hz)" if i == 0 else None
            _formatar_eixo(ax, subtitulo, ylabel=ylabel, pos_legenda="lower right")

        axes[0].set_ylim(0, maior_y * 1.2 if maior_y > 0 else 100)
        fig.suptitle(titulo, fontsize=15, y=1.04)
        plt.tight_layout()
        plt.show()
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        maior_y = 0.0

        for idx, (lbl_val, lbl_nome) in enumerate(dic_classes.items()):
            vetores = X_plot[y == lbl_val]
            if len(vetores) == 0:
                continue

            media_std = np.nanmean(vetores, axis=0)
            if not np.all(np.isnan(media_std)):
                maior_y = max(maior_y, float(np.nanmax(media_std)))

            cor = cores[idx % len(cores)]
            ax.plot(x_axis, media_std, label=f"{lbl_nome} (n={len(vetores)})", color=cor, linewidth=2.5)

        ax.set_ylim(0, maior_y * 1.2 if maior_y > 0 else 100)
        _formatar_eixo(ax, titulo, ylabel="Média da Flutuação da F0 (Hz)", pos_legenda="lower right")
        plt.tight_layout()
        plt.show()