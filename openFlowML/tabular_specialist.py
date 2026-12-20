"""
Level-1C Tabular GBDT Specialist for OpenFlow (Phase D).

Provides genuine model-family diversity alongside Level-1A Neural Hydro-MoE and
Level-1B Kinematic Channel Routing: tree ensembles excel on sharp nonlinear
thresholds (regulated dam release steps, sudden rain-on-snow thresholds,
saturation excess) and station-level residual corrections.

Uses `lightgbm.LGBMRegressor` when `lightgbm` is installed, with a seamless
`sklearn.ensemble.HistGradientBoostingRegressor` fallback (identical histogram
GBDT algorithm) so training, CV, and testing run cleanly in every environment.
"""

import logging
import os
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

TABULAR_FEATURE_NAMES: List[str] = [
    'last_flow',
    'q_delta_1d',
    'q_delta_3d',
    'q_delta_7d',
    'q_std_14d',
    'enc_mean_f1',
    'enc_mean_f2',
    'enc_recent_f3',
    'dec_day_f0',
    'dec_day_f1',
    'dec_day_f2',
    'dec_cum_f2',
    'lead_day_norm',
    'doy_sin',
    'doy_cos',
]


def extract_tabular_features(
    encoder_X: np.ndarray,
    decoder_X: np.ndarray,
    persistence: np.ndarray,
    static_X: Optional[np.ndarray] = None,
    *,
    enc_features: Optional[Sequence[str]] = None,
    dec_features: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """
    Build strictly causal per-`(sample, lead_day)` tabular feature matrix of
    shape `(N, D_lead, F_tab)` from windowed arrays.

    Works with any encoder/decoder schema (`full` or `distilled`), resolving
    semantic columns (`doy_sin`, `doy_cos`, `precipitation`/`rain_near`,
    `TMAX`/`temp_mean`, `swe_basin`/`SWE`) by name with safe positional fallback.
    """
    enc = np.asarray(encoder_X, dtype='float32')
    dec = np.asarray(decoder_X, dtype='float32')
    pers = np.asarray(persistence, dtype='float32')
    n, enc_len, n_ef = enc.shape
    _, dec_len, n_df = dec.shape

    def _idx(names: Optional[Sequence[str]], candidates: Sequence[str], default: int, max_dim: int) -> int:
        if names:
            for c in candidates:
                if c in names:
                    return int(names.index(c))
        return min(max(default, 0), max(max_dim - 1, 0))

    q_i = _idx(enc_features, ('Max Flow', 'Min Flow', 'q_mean'), 0, n_ef)
    e1_i = _idx(enc_features, ('precipitation', 'rain_near', 'TMAX'), 1, n_ef)
    e2_i = _idx(enc_features, ('swe_basin', 'SWE', 'melt_potential_idx'), 2, n_ef)
    e3_i = _idx(enc_features, ('sm_rootzone', 'sm_effective_sat', 'baseflow_q'), 3, n_ef)

    d0_i = _idx(dec_features, ('TMIN', 'temp_mean'), 0, n_df)
    d1_i = _idx(dec_features, ('TMAX', 'temp_range', 'srad'), 1, n_df)
    d2_i = _idx(dec_features, ('precipitation', 'rain_near'), 2, n_df)
    sin_i = _idx(dec_features, ('doy_sin',), n_df - 2, n_df)
    cos_i = _idx(dec_features, ('doy_cos',), n_df - 1, n_df)

    q_seq = enc[:, :, q_i]
    last_q = pers.mean(axis=-1) if pers.ndim == 2 else pers
    d1 = q_seq[:, -1] - q_seq[:, max(enc_len - 2, 0)]
    d3 = q_seq[:, -1] - q_seq[:, max(enc_len - 4, 0)]
    d7 = q_seq[:, -1] - q_seq[:, max(enc_len - 8, 0)]
    q_std = np.std(q_seq[:, max(enc_len - 14, 0):], axis=1)
    em1 = np.mean(enc[:, max(enc_len - 7, 0):, e1_i], axis=1)
    em2 = np.mean(enc[:, max(enc_len - 7, 0):, e2_i], axis=1)
    em3 = enc[:, -1, e3_i]

    lead_norm = np.arange(1, dec_len + 1, dtype='float32') / float(dec_len)
    dec_cum2 = np.cumsum(dec[:, :, d2_i], axis=1)

    base_feats = np.zeros((n, dec_len, 15), dtype='float32')
    base_feats[:, :, 0] = last_q[:, None]
    base_feats[:, :, 1] = d1[:, None]
    base_feats[:, :, 2] = d3[:, None]
    base_feats[:, :, 3] = d7[:, None]
    base_feats[:, :, 4] = q_std[:, None]
    base_feats[:, :, 5] = em1[:, None]
    base_feats[:, :, 6] = em2[:, None]
    base_feats[:, :, 7] = em3[:, None]
    base_feats[:, :, 8] = dec[:, :, d0_i]
    base_feats[:, :, 9] = dec[:, :, d1_i]
    base_feats[:, :, 10] = dec[:, :, d2_i]
    base_feats[:, :, 11] = dec_cum2
    base_feats[:, :, 12] = lead_norm[None, :]
    base_feats[:, :, 13] = dec[:, :, sin_i]
    base_feats[:, :, 14] = dec[:, :, cos_i]

    if static_X is not None and np.asarray(static_X).size > 0:
        st = np.asarray(static_X, dtype='float32')
        st_rep = np.broadcast_to(st[:, None, :], (n, dec_len, st.shape[-1]))
        return np.concatenate([base_feats, st_rep], axis=-1)
    return base_feats


class TabularGBDTSpecialist:
    """
    Level-1C Tabular GBDT Residual Forecaster.

    Predicts `delta = target_mean - persistence_mean` in scaled log1p-flow space
    across all leads jointly (conditioned on `lead_day_norm` + static catchment
    attributes), reconstructing `q_pred = persistence + delta_hat`.
    """

    def __init__(
        self,
        *,
        max_iter: int = 120,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 20,
        random_state: int = 42,
        prefer_lightgbm: bool = True,
    ):
        self.params = dict(
            max_iter=int(max_iter),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            min_samples_leaf=int(min_samples_leaf),
            random_state=int(random_state),
        )
        self.prefer_lightgbm = bool(prefer_lightgbm)
        self.backend = 'unfitted'
        self.model = None
        self.enc_features: Optional[List[str]] = None
        self.dec_features: Optional[List[str]] = None

    def _make_estimator(self):
        if self.prefer_lightgbm:
            try:
                import lightgbm as lgb
                self.backend = 'lightgbm'
                return lgb.LGBMRegressor(
                    n_estimators=self.params['max_iter'],
                    max_depth=self.params['max_depth'],
                    learning_rate=self.params['learning_rate'],
                    min_child_samples=self.params['min_samples_leaf'],
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.params['random_state'],
                    verbose=-1,
                )
            except ImportError:
                pass
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.backend = 'sklearn_hgb'
        return HistGradientBoostingRegressor(
            loss='absolute_error',
            max_iter=self.params['max_iter'],
            max_depth=self.params['max_depth'],
            learning_rate=self.params['learning_rate'],
            min_samples_leaf=self.params['min_samples_leaf'],
            random_state=self.params['random_state'],
        )

    def fit(
        self,
        encoder_X: np.ndarray,
        decoder_X: np.ndarray,
        persistence: np.ndarray,
        target_Y: np.ndarray,
        static_X: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        *,
        enc_features: Optional[Sequence[str]] = None,
        dec_features: Optional[Sequence[str]] = None,
    ) -> 'TabularGBDTSpecialist':
        self.enc_features = list(enc_features) if enc_features else None
        self.dec_features = list(dec_features) if dec_features else None
        X_3d = extract_tabular_features(
            encoder_X, decoder_X, persistence, static_X,
            enc_features=self.enc_features, dec_features=self.dec_features,
        )
        n, dec_len, f_dim = X_3d.shape
        pers_mean = np.asarray(persistence, dtype='float32')
        if pers_mean.ndim == 2:
            pers_mean = pers_mean.mean(axis=-1)
        y_mean = np.asarray(target_Y, dtype='float32')
        if y_mean.ndim == 3:
            y_mean = y_mean.mean(axis=-1)
        delta_y = (y_mean - pers_mean[:, None]).reshape(n * dec_len)
        X_flat = X_3d.reshape(n * dec_len, f_dim)

        w_flat = None
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype='float32')
            w_flat = np.repeat(w, dec_len)

        est = self._make_estimator()
        if w_flat is not None:
            est.fit(X_flat, delta_y, sample_weight=w_flat)
        else:
            est.fit(X_flat, delta_y)
        self.model = est
        return self

    def predict(
        self,
        encoder_X: np.ndarray,
        decoder_X: np.ndarray,
        persistence: np.ndarray,
        static_X: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict scaled daily flow `(N, dec_len)`."""
        if self.model is None:
            raise RuntimeError("TabularGBDTSpecialist must be fitted before predict()")
        X_3d = extract_tabular_features(
            encoder_X, decoder_X, persistence, static_X,
            enc_features=self.enc_features, dec_features=self.dec_features,
        )
        n, dec_len, f_dim = X_3d.shape
        pers_mean = np.asarray(persistence, dtype='float32')
        if pers_mean.ndim == 2:
            pers_mean = pers_mean.mean(axis=-1)
        delta_hat = self.model.predict(X_3d.reshape(n * dec_len, f_dim)).reshape(n, dec_len)
        return (pers_mean[:, None] + delta_hat).astype('float32')

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'params': self.params,
                'backend': self.backend,
                'model': self.model,
                'enc_features': self.enc_features,
                'dec_features': self.dec_features,
            }, f)

    @classmethod
    def load(cls, path: str) -> 'TabularGBDTSpecialist':
        with open(path, 'rb') as f:
            data = pickle.load(f)
        obj = cls(**data['params'])
        obj.backend = data['backend']
        obj.model = data['model']
        obj.enc_features = data.get('enc_features')
        obj.dec_features = data.get('dec_features')
        return obj


def fit_oof_gbdt_predictions(
    encoder_X: np.ndarray,
    decoder_X: np.ndarray,
    persistence: np.ndarray,
    target_Y: np.ndarray,
    static_X: Optional[np.ndarray] = None,
    *,
    n_folds: int = 3,
    enc_features: Optional[Sequence[str]] = None,
    dec_features: Optional[Sequence[str]] = None,
    max_iter: int = 80,
) -> Tuple[np.ndarray, TabularGBDTSpecialist]:
    """
    Generate leak-free out-of-fold Level-1C predictions `(N, dec_len)` via
    contiguous time/block splits for Level-2 Meta-Stacker training, plus a
    final GBDT fitted on 100% of samples for deployment.
    """
    n = len(encoder_X)
    dec_len = decoder_X.shape[1]
    oof = np.zeros((n, dec_len), dtype='float32')
    fold_ids = np.floor(np.arange(n) * n_folds / max(n, 1)).astype(int)
    fold_ids = np.clip(fold_ids, 0, n_folds - 1)

    for k in range(n_folds):
        va = fold_ids == k
        tr = ~va
        if not tr.any() or not va.any():
            continue
        m = TabularGBDTSpecialist(max_iter=max_iter, random_state=42 + k)
        m.fit(
            encoder_X[tr], decoder_X[tr], persistence[tr], target_Y[tr],
            static_X[tr] if static_X is not None else None,
            enc_features=enc_features, dec_features=dec_features,
        )
        oof[va] = m.predict(
            encoder_X[va], decoder_X[va], persistence[va],
            static_X[va] if static_X is not None else None,
        )

    final_model = TabularGBDTSpecialist(max_iter=max_iter, random_state=42)
    final_model.fit(
        encoder_X, decoder_X, persistence, target_Y, static_X,
        enc_features=enc_features, dec_features=dec_features,
    )
    return oof, final_model
