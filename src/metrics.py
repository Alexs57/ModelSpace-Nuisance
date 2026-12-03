"""Evaluation: does the representation cluster by FAULT or by CONDITION?"""
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")


def _cv(clf, X, y, groups=None):
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        return float(cross_val_score(clf, X, y, cv=cv).mean())
    n = min(5, len(np.unique(groups)))
    cv = StratifiedGroupKFold(n, shuffle=True, random_state=0)
    return float(cross_val_score(clf, X, y, cv=cv, groups=groups).mean())


def evaluate(X, fault, cond, groups=None):
    """All numbers on the EVAL set only.

    f_nmi/f_ari : unsupervised geometry vs fault labels (primary, open-world)
    c_nmi       : unsupervised geometry vs condition labels (want LOW)
    f_knn       : supervised info ceiling for fault (5-NN)
    c_probe     : linear condition probe accuracy (nuisance leakage, want LOW)
    f_lda       : oracle LDA fault accuracy (linear separability ceiling)

    groups: optional unit ids (e.g. physical bearing). When given, supervised
    scores use StratifiedGroupKFold so windows from one unit never appear in
    both train and test (unit-level generalization, no leakage).
    """
    km_f = KMeans(len(set(fault)), n_init=10, random_state=0).fit_predict(X)
    km_c = KMeans(len(set(cond)), n_init=10, random_state=0).fit_predict(X)
    return dict(
        f_nmi=float(normalized_mutual_info_score(fault, km_f)),
        f_ari=float(adjusted_rand_score(fault, km_f)),
        c_nmi=float(normalized_mutual_info_score(cond, km_c)),
        f_knn=_cv(KNeighborsClassifier(5), X, fault, groups),
        c_probe=_cv(LogisticRegression(max_iter=2000), X, cond, groups),
        f_lda=_cv(LinearDiscriminantAnalysis(), X, fault, groups),
    )


def stability_within_cell(X, fault, cond):
    """Identifiability proxy: same (fault, condition) cell, different noise
    draws -> how aligned are the fitted representations? Mean pairwise cosine
    after global centering (1.0 = perfectly repeatable fits)."""
    Xc = X - X.mean(0)
    vals = []
    for f in sorted(set(fault)):
        for c in sorted(set(cond)):
            m = (fault == f) & (cond == c)
            if m.sum() < 3:
                continue
            U = Xc[m]
            U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
            C = U @ U.T
            n = C.shape[0]
            vals.append((C.sum() - n) / (n * (n - 1)))
    return float(np.mean(vals))
