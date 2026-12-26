import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from tqdm.auto import tqdm

from config import FEATURES_ALVO

warnings.filterwarnings("ignore")


def carregar_dados_completos(arquivo_cache):
    if not os.path.exists(arquivo_cache):
        raise FileNotFoundError(
            f"Falta: {arquivo_cache}. Certifique-se de ter rodado a extração definitiva."
        )

    with open(arquivo_cache, "rb") as f:
        dados = pickle.load(f)

    X_pausa = dados["X_pausa"]
    X_pausa_asc = dados["X_pausa_asc"]
    X_pausa_desc = dados["X_pausa_desc"]
    X_smile = {
        col: dados["X_smile"][col]
        for col in FEATURES_ALVO
        if col in dados["X_smile"]
    }
    X_f0 = dados["X_f0"]
    y_puro = dados["y_puro"]

    return X_pausa, X_pausa_asc, X_pausa_desc, X_smile, X_f0, y_puro


def preparar_feature_asma(X_p, X_pa, X_pd, X_sm, X_f, y, cenario):
    if cenario == "SEM_ASMA":
        m = np.isin(y, [0, 2])
        y_b = np.where(y[m] == 2, 1, 0)
    elif cenario == "ASMA_PACIENTE":
        m = np.isin(y, [0, 1, 2])
        y_b = np.where(np.isin(y[m], [1, 2]), 1, 0)
    elif cenario == "ASMA_CONTROLE":
        m = np.isin(y, [0, 1, 2])
        y_b = np.where(np.isin(y[m], [0, 1]), 0, 1)
    else:
        raise ValueError(f"Cenário inválido: {cenario}")

    X_sm_filtrado = {col: arr[m] for col, arr in X_sm.items()}
    return X_p[m], X_pa[m], X_pd[m], X_sm_filtrado, X_f[m], y_b


def _empilhar_smile(dict_a, dict_b):
    return {
        col: np.vstack([dict_a[col], dict_b[col]])
        for col in dict_a
        if col in dict_b
    }


def montar_bases(cache_fase1, cache_asma, cache_fase2):
    X_p_f1, X_pa_f1, X_pd_f1, X_sm_f1, X_f0_f1, y_f1 = carregar_dados_completos(cache_fase1)
    X_p_as, X_pa_as, X_pd_as, X_sm_as, X_f0_as, y_as = carregar_dados_completos(cache_asma)
    X_p_f2, X_pa_f2, X_pd_f2, X_sm_f2, X_f0_f2, y_f2 = carregar_dados_completos(cache_fase2)

    X_p_sa, X_pa_sa, X_pd_sa, X_sm_sa, X_f0_sa, y_sa = preparar_feature_asma(
        X_p_as, X_pa_as, X_pd_as, X_sm_as, X_f0_as, y_as, "SEM_ASMA"
    )
    X_p_ap, X_pa_ap, X_pd_ap, X_sm_ap, X_f0_ap, y_ap = preparar_feature_asma(
        X_p_as, X_pa_as, X_pd_as, X_sm_as, X_f0_as, y_as, "ASMA_PACIENTE"
    )
    X_p_ac, X_pa_ac, X_pd_ac, X_sm_ac, X_f0_ac, y_ac = preparar_feature_asma(
        X_p_as, X_pa_as, X_pd_as, X_sm_as, X_f0_as, y_as, "ASMA_CONTROLE"
    )

    return {
        "1ª Fase": (X_p_f1, X_pa_f1, X_pd_f1, X_sm_f1, X_f0_f1, y_f1),
        "2ª Fase": (X_p_f2, X_pa_f2, X_pd_f2, X_sm_f2, X_f0_f2, y_f2),
        "IR (Sem Asma)": (X_p_sa, X_pa_sa, X_pd_sa, X_sm_sa, X_f0_sa, y_sa),
        "IR (Asma como Pct)": (X_p_ap, X_pa_ap, X_pd_ap, X_sm_ap, X_f0_ap, y_ap),
        "IR (Asma como Ctrl)": (X_p_ac, X_pa_ac, X_pd_ac, X_sm_ac, X_f0_ac, y_ac),
        "1ª Fase + IR (Sem Asma)": (
            np.vstack([X_p_f1, X_p_sa]),
            np.vstack([X_pa_f1, X_pa_sa]),
            np.vstack([X_pd_f1, X_pd_sa]),
            _empilhar_smile(X_sm_f1, X_sm_sa),
            np.vstack([X_f0_f1, X_f0_sa]),
            np.concatenate([y_f1, y_sa]),
        ),
        "1ª Fase + IR (Asma Pct)": (
            np.vstack([X_p_f1, X_p_ap]),
            np.vstack([X_pa_f1, X_pa_ap]),
            np.vstack([X_pd_f1, X_pd_ap]),
            _empilhar_smile(X_sm_f1, X_sm_ap),
            np.vstack([X_f0_f1, X_f0_ap]),
            np.concatenate([y_f1, y_ap]),
        ),
        "1ª Fase + IR (Asma Ctrl)": (
            np.vstack([X_p_f1, X_p_ac]),
            np.vstack([X_pa_f1, X_pa_ac]),
            np.vstack([X_pd_f1, X_pd_ac]),
            _empilhar_smile(X_sm_f1, X_sm_ac),
            np.vstack([X_f0_f1, X_f0_ac]),
            np.concatenate([y_f1, y_ac]),
        ),
    }


def _criar_pipe(clf):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def treinar_e_avaliar(dicionario_datasets, cenario_nome, modo_treino, random_seed=42):
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    resultados = []
    combinacoes = []

    def extr_b(n):
        b = set()
        if "1ª FASE" in n.upper():
            b.add("FASE1")
        if "2ª FASE" in n.upper():
            b.add("FASE2")
        if "IR" in n.upper():
            b.add("IR")
        return b

    for nome_treino in dicionario_datasets:
        for nome_teste in dicionario_datasets:
            if nome_treino == nome_teste:
                continue
            if "+" in nome_teste:
                continue
            if len(extr_b(nome_treino).intersection(extr_b(nome_teste))) > 0:
                continue
            combinacoes.append((nome_treino, nome_teste))

    for n_tr, n_te in tqdm(combinacoes, desc=f"Treinando: {cenario_nome}"):
        X_p_tr, X_pa_tr, X_pd_tr, X_sm_tr, X_f_tr, y_tr = dicionario_datasets[n_tr]
        X_p_te, X_pa_te, X_pd_te, X_sm_te, X_f_te, y_te = dicionario_datasets[n_te]

        if modo_treino == "PAUSA":
            X_b, X_t = X_p_tr, X_p_te
        elif modo_treino == "PAUSA_ASC":
            X_b, X_t = X_pa_tr, X_pa_te
        elif modo_treino == "PAUSA_DESC":
            X_b, X_t = X_pd_tr, X_pd_te
        elif modo_treino == "F0":
            X_b, X_t = X_f_tr, X_f_te
        elif modo_treino in X_sm_tr and modo_treino in X_sm_te:
            X_b, X_t = X_sm_tr[modo_treino], X_sm_te[modo_treino]
        else:
            raise ValueError(f"Modo de treino inválido: {modo_treino}")

        grids = {
            "RF": (
                _criar_pipe(RandomForestClassifier(random_state=random_seed, class_weight="balanced")),
                {"clf__n_estimators": [50, 100], "clf__max_depth": [None, 10]},
            ),
            "SVC": (
                _criar_pipe(SVC(probability=True, random_state=random_seed, class_weight="balanced")),
                {"clf__C": [0.1, 1], "clf__kernel": ["linear", "rbf"]},
            ),
            "LR": (
                _criar_pipe(LogisticRegression(random_state=random_seed, class_weight="balanced", max_iter=1000)),
                {"clf__C": [0.1, 1]},
            ),
            "KNN": (
                _criar_pipe(KNeighborsClassifier()),
                {"clf__n_neighbors": [3, 5], "clf__weights": ["uniform"]},
            ),
            "GB": (
                _criar_pipe(GradientBoostingClassifier(random_state=random_seed)),
                {"clf__n_estimators": [50], "clf__learning_rate": [0.1]},
            ),
            "DT": (
                _criar_pipe(DecisionTreeClassifier(random_state=random_seed, class_weight="balanced")),
                {"clf__max_depth": [5, 10]},
            ),
            "NB": (
                _criar_pipe(GaussianNB()),
                {},
            ),
        }

        f1_sc = {"Treino": n_tr, "Teste": n_te}
        lista_est = []
        for n_m, (pipe, p_grid) in grids.items():
            gs = GridSearchCV(pipe, p_grid, cv=cv_strategy, scoring="f1_macro", n_jobs=-1).fit(X_b, y_tr)
            me = gs.best_estimator_
            lista_est.append((n_m, me))
            f1_sc[f"CV_{n_m}"] = gs.best_score_
            f1_sc[f"Teste_{n_m}"] = f1_score(y_te, me.predict(X_t), average="macro")

        v_clf = VotingClassifier(estimators=lista_est, voting="soft").fit(X_b, y_tr)
        f1_sc["CV_VOTING"] = cross_val_score(v_clf, X_b, y_tr, cv=cv_strategy, scoring="f1_macro", n_jobs=-1).mean()
        f1_sc["Teste_VOTING"] = f1_score(y_te, v_clf.predict(X_t), average="macro")
        resultados.append(f1_sc)

    colunas = [
        "Treino", "Teste",
        "CV_RF", "Teste_RF",
        "CV_SVC", "Teste_SVC",
        "CV_LR", "Teste_LR",
        "CV_KNN", "Teste_KNN",
        "CV_GB", "Teste_GB",
        "CV_DT", "Teste_DT",
        "CV_NB", "Teste_NB",
        "CV_VOTING", "Teste_VOTING",
    ]
    return pd.DataFrame(resultados)[colunas]


def exportar_resultados(df, sufixo, pasta_saida="resultados"):
    os.makedirs(pasta_saida, exist_ok=True)
    caminho_csv = os.path.join(pasta_saida, f"resultados_{sufixo}.csv")
    caminho_xlsx = os.path.join(pasta_saida, f"resultados_{sufixo}.xlsx")
    nome_aba = sufixo[:31]

    df.to_csv(caminho_csv, index=False, encoding="utf-8-sig", sep=";")
    try:
        import openpyxl  # noqa: F401

        with pd.ExcelWriter(caminho_xlsx, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=nome_aba, index=False)
            ws = writer.sheets[nome_aba]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    max([len(str(c.value)) for c in col if c.value] + [0]) + 2, 35
                )
    except ImportError:
        pass
