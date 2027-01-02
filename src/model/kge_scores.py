"""Fonctions de score interchangeables (TransE / DistMult / ComplEx).

Convention du depot : `score_fun` renvoie une DISTANCE (plus petit = meilleur), car la
perte est MarginRankingLoss(p, n, y=-1). Pour DistMult / ComplEx on renvoie donc
-similarite. `all_scores` renvoie au contraire un score "plus grand = meilleur" pour
le classement (predict).

ComplEx : la partie reelle est portee par les coordonnees paires (0,2,4,...) et la partie
imaginaire par les coordonnees impaires. Cet entrelacement est necessaire pour que
l'extension de dimension de SAGE (on ajoute des coordonnees a la fin, les anciennes sont
conservees) ne change pas le sens des anciennes coordonnees.
"""
import torch

MODELS = ('TransE', 'DistMult', 'ComplEx')


def split_complex(x):
    return x[..., 0::2], x[..., 1::2]


def distance(name, s, r, o):
    """s, r, o : (n, d) deja normalises. Renvoie (n,) ; plus petit = plus plausible."""
    if name == 'TransE':
        return torch.norm(s + r - o, 1, -1)
    if name == 'DistMult':
        return -(s * r * o).sum(-1)
    if name == 'ComplEx':
        sr, si = split_complex(s)
        rr, ri = split_complex(r)
        orr, oi = split_complex(o)
        sim = (sr * rr * orr + si * rr * oi + sr * ri * oi - si * ri * orr).sum(-1)
        return -sim
    raise ValueError('embedding_model inconnu : %s' % name)


def all_scores(name, s, r, o_all):
    """s, r : (B, d) ; o_all : (N, d). Renvoie (B, N) ; plus grand = plus plausible."""
    if name == 'TransE':
        return 9.0 - torch.norm((s + r).unsqueeze(1) - o_all, p=1, dim=2)
    if name == 'DistMult':
        return (s * r) @ o_all.t()
    if name == 'ComplEx':
        sr, si = split_complex(s)
        rr, ri = split_complex(r)
        orr, oi = split_complex(o_all)
        q_re = sr * rr - si * ri
        q_im = si * rr + sr * ri
        return q_re @ orr.t() + q_im @ oi.t()
    raise ValueError('embedding_model inconnu : %s' % name)
