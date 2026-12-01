"""Ventanas y adaptación de anclas tsxv a bloques de validación evaluables."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SIZES = (7, 14, 21, 28)
STRATEGIES = ('groupKFold', 'forwardChaining', 'kFold')


def windows(values, lag, horizon):
    w = sliding_window_view(np.asarray(values, dtype=float), lag+horizon)
    return w[:, :lag].copy(), w[:, lag:].copy(), np.arange(lag, lag+len(w))


def split_indices(n, lag, horizon, strategy, smoke=False):
    """Índices de inicio de target (no valores). Purga intersección de targets.
    tsxv selecciona anclas con salto grueso; se expanden a bloques diarios.
    K-Fold reproduce las anclas válidas de tsxv sin materializar sus arrays.
    Smoke usa particiones reducidas independientes.
    """
    origins = np.arange(lag, n-horizon+1)
    jump = max(30, (n-lag-horizon)//12)
    if smoke:
        chunks = np.array_split(origins, 5)
        blocks = [chunks[2], chunks[3], chunks[4]] if strategy == 'forwardChaining' else ([chunks[0], chunks[2], chunks[4]] if strategy == 'kFold' else [chunks[1], chunks[3], np.r_[chunks[0], chunks[4]]])
    else:
        if strategy == 'kFold':
            # tsxv puede no terminar si j supera las ventanas disponibles:
            # el bucle interno sale antes de llegar a i == j, sin activar theEnd.
            # La primera fecha objetivo de validación es (j-1)*jump + 2*lag.
            # Enumerar solo anclas válidas, comenzando en j=2.
            anchors = np.arange(jump + 2*lag, n-horizon+1, jump)
            folds = (np.arange(v, v+horizon)[None, :] for v in anchors)
        else:
            from tsxv import splitTrainVal as tsv
            funcs = {'groupKFold': tsv.split_train_val_groupKFold,
                     'forwardChaining': tsv.split_train_val_forwardChaining}
            _, _, _, ycv = funcs[strategy](np.arange(n), lag, horizon, jump)
            folds = ycv.values() if isinstance(ycv, dict) else ycv
        blocks = []
        for fold in folds:
            a = np.asarray(fold).reshape(-1, horizon)[:, 0].astype(int)
            if not len(a):
                continue
            block = np.unique(np.concatenate([np.arange(v, min(v+jump, n-horizon+1)) for v in a]))
            block = block[block >= lag]
            if len(block) >= 25 and (strategy != 'forwardChaining' or block[0] >= lag+max(60, n//3)):
                blocks.append(block)
        if len(blocks) > 5:
            blocks = [blocks[i] for i in np.linspace(0, len(blocks)-1, 5, dtype=int)]
    out = []
    for val in blocks:
        val = np.unique(val)
        if strategy == 'forwardChaining':
            train = origins[origins+horizon-1 < val.min()]
        else:
            # Excluir todos los targets de train que intersecten algún target de val.
            forbidden = np.zeros(n, dtype=bool)
            for v in val:
                forbidden[max(0, v-horizon+1):min(n, v+horizon)] = True
            train = origins[~forbidden[origins]]
        if len(train) >= 30 and len(val) >= 20:
            out.append((train, val))
    if len(out) < 2:
        raise RuntimeError(f'Folds insuficientes: {strategy}, L={lag}, H={horizon}')
    return out
