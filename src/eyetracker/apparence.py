"""Sources de regard vertical autres que la géométrie de l'iris (branche v2.c) : régresseurs légers
(numpy seul) utilisés par l'analyse hors ligne du banc (banc/vertical.py, banc/yeux.py).

Un régresseur a la forme `fit(x, y, poids=None) -> self` et `predict(x) -> y`."""
import numpy as np


class Ridge:
    """Régression ridge sur des colonnes centrées réduites (lam : par échantillon), avec ordonnée à
    l'origine non pénalisée. Poids par échantillon facultatifs (renormalisés à leur moyenne)."""

    def __init__(self, lam=1e-3):
        self.lam = lam

    def fit(self, x, y, poids=None):
        x = np.asarray(x, dtype=float).reshape(len(y), -1)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(x)) if poids is None else np.asarray(poids, dtype=float)
        w = w / w.mean()
        self.mu = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x - self.mu) ** 2, axis=0, weights=w))
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        a = np.column_stack([(x - self.mu) / self.sd, np.ones(len(x))])
        sw = np.sqrt(w)[:, None]
        pen = self.lam * len(x) * np.diag([1.0] * x.shape[1] + [0.0])
        aw = a * sw
        self.coef = np.linalg.solve(aw.T @ aw + pen, aw.T @ (y[:, None] * sw if y.ndim == 1 else y * sw))
        if y.ndim == 1:
            self.coef = self.coef[:, 0]
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        return np.column_stack([(x - self.mu) / self.sd, np.ones(len(x))]) @ self.coef


# --- Caractéristiques des vignettes ---------------------------------------------------------------
def normaliser(vignettes):
    """(n, 2, h, w) uint8 -> float32 centré réduit œil par œil (insensible à l'exposition)."""
    v = np.asarray(vignettes, dtype=np.float32)
    mu = v.mean(axis=(-2, -1), keepdims=True)
    sd = v.std(axis=(-2, -1), keepdims=True)
    return (v - mu) / np.maximum(sd, 1.0)


def reduire(v, facteur):
    """Moyenne par blocs facteur × facteur des deux derniers axes (tronqués au multiple)."""
    h, w = v.shape[-2] // facteur * facteur, v.shape[-1] // facteur * facteur
    v = v[..., :h, :w]
    return v.reshape(*v.shape[:-2], h // facteur, facteur, w // facteur, facteur).mean(axis=(-3, -1))


def pixels(vignettes, facteur=3):
    """Pixels normalisés, réduits par blocs, à plat : (n, 2 · h/f · w/f)."""
    v = reduire(normaliser(vignettes), facteur)
    return v.reshape(len(v), -1)


def profils(vignettes, bande=0.4):
    """Profils d'intensité de chaque œil : vertical (moyenne des colonnes de la bande centrale, de
    largeur `bande`) et horizontal (moyenne des lignes) : (n, 2 · (h + w))."""
    v = normaliser(vignettes)
    w = v.shape[-1]
    a, b = int(w * (0.5 - bande / 2)), int(np.ceil(w * (0.5 + bande / 2)))
    vert = v[..., a:b].mean(axis=-1)
    horiz = v.mean(axis=-2)
    return np.concatenate([vert, horiz], axis=-1).reshape(len(v), -1)


class RidgeACP:
    """Ridge sur les premières composantes principales des colonnes (pixels ou profils)."""

    def __init__(self, n_composantes=20, lam=1e-3):
        self.n, self.lam = n_composantes, lam

    def fit(self, x, y, poids=None):
        x = np.asarray(x, dtype=float).reshape(len(y), -1)
        self.mu = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mu, full_matrices=False)
        self.axes = vt[:min(self.n, len(vt))]
        self.ridge = Ridge(self.lam).fit((x - self.mu) @ self.axes.T, y, poids)
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        return self.ridge.predict((x - self.mu) @ self.axes.T)


# --- Petit réseau convolutif (numpy seul) ---------------------------------------------------------
def _fenetres(x, k):
    """(n, c, h, w) -> (n, c, h-k+1, w-k+1, k, k) sans copie."""
    return np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))


def _conv(x, w, b):
    """Convolution « valide » : x (n, c, h, w), w (f, c, k, k) -> (n, f, h-k+1, w-k+1)."""
    return np.einsum("nchwij,fcij->nfhw", _fenetres(x, w.shape[-1]), w, optimize=True) + b[None, :, None, None]


def _conv_retour(x, w, d):
    """Gradients de _conv : (d entrée, d poids, d biais) pour d = d sortie."""
    k = w.shape[-1]
    dw = np.einsum("nchwij,nfhw->fcij", _fenetres(x, k), d, optimize=True)
    dp = np.pad(d, ((0, 0), (0, 0), (k - 1, k - 1), (k - 1, k - 1)))
    dx = np.einsum("nfhwij,fcij->nchw", _fenetres(dp, k), w[:, :, ::-1, ::-1], optimize=True)
    return dx, dw, d.sum(axis=(0, 2, 3))


def _pool(x):
    """Max 2 × 2 (dimensions tronquées au pair) : (sortie, masque de l'argmax)."""
    n, c, h, w = x.shape
    x = x[:, :, :h // 2 * 2, :w // 2 * 2]
    b = x.reshape(n, c, h // 2, 2, w // 2, 2)
    m = b.max(axis=(3, 5))
    masque = b == m[:, :, :, None, :, None]
    masque = masque / masque.sum(axis=(3, 5), keepdims=True)   # ex aequo : gradient partagé
    return m, (masque, (h, w))


def _pool_retour(d, cache):
    masque, (h, w) = cache
    dx = np.zeros((d.shape[0], d.shape[1], h, w), dtype=d.dtype)
    dx[:, :, :h // 2 * 2, :w // 2 * 2] = (masque * d[:, :, :, None, :, None]).reshape(
        d.shape[0], d.shape[1], h // 2 * 2, w // 2 * 2)
    return dx


class PetitCNN:
    """CNN minimal pour régresser un angle depuis les vignettes des deux yeux (empilées en canaux).

    Vignettes normalisées, réduites de moitié (18 × 30), puis : conv 3×3 (f1) · ReLU · max 2×2 ·
    conv 3×3 (f2) · ReLU · max 2×2 · dense (n_cache) · ReLU · dense 1. Adam, perte quadratique
    pondérée, décroissance des poids, variations de contraste et bruit en augmentation. Assez
    petit pour s'entraîner en quelques secondes sur CPU avec quelques centaines d'images, et pour
    une prédiction de l'ordre de 0,1 ms par image (mesurée par banc/yeux.py)."""

    def __init__(self, forme=(2, 36, 60), f1=8, f2=16, n_cache=32, epoques=150, lot=32, pas=3e-3,
                 decroissance=1e-4, augmenter=True, graine=0):
        self.forme, self.f1, self.f2, self.n_cache = tuple(forme), f1, f2, n_cache
        self.epoques, self.lot, self.pas, self.decroissance = epoques, lot, pas, decroissance
        self.augmenter, self.graine = augmenter, graine

    def _entree(self, x):
        x = np.asarray(x).reshape(len(x), *self.forme)
        return reduire(normaliser(x), 2).astype(np.float32)

    def _init(self, entree, rng):
        c, h, w = entree.shape[1:]
        h1, w1 = (h - 2) // 2, (w - 2) // 2
        h2, w2 = (h1 - 2) // 2, (w1 - 2) // 2
        n_plat = self.f2 * h2 * w2

        def he(*s, fan):
            return (rng.normal(0, np.sqrt(2.0 / fan), s)).astype(np.float32)
        self.params = {
            "w1": he(self.f1, c, 3, 3, fan=c * 9), "b1": np.zeros(self.f1, np.float32),
            "w2": he(self.f2, self.f1, 3, 3, fan=self.f1 * 9), "b2": np.zeros(self.f2, np.float32),
            "w3": he(n_plat, self.n_cache, fan=n_plat), "b3": np.zeros(self.n_cache, np.float32),
            "w4": he(self.n_cache, 1, fan=self.n_cache) * 0.1, "b4": np.zeros(1, np.float32)}

    def _avant(self, x):
        p = self.params
        z1 = _conv(x, p["w1"], p["b1"])
        a1, c1 = _pool(np.maximum(z1, 0))
        z2 = _conv(a1, p["w2"], p["b2"])
        a2, c2 = _pool(np.maximum(z2, 0))
        plat = a2.reshape(len(x), -1)
        z3 = plat @ p["w3"] + p["b3"]
        a3 = np.maximum(z3, 0)
        sortie = (a3 @ p["w4"] + p["b4"])[:, 0]
        return sortie, (x, z1, c1, a1, z2, c2, a2, plat, z3, a3)

    def _arriere(self, d, cache):
        p = self.params
        x, z1, c1, a1, z2, c2, a2, plat, z3, a3 = cache
        g = {}
        d = d[:, None]
        g["w4"], g["b4"] = a3.T @ d, d.sum(axis=0)
        d = (d @ p["w4"].T) * (z3 > 0)
        g["w3"], g["b3"] = plat.T @ d, d.sum(axis=0)
        d = (d @ p["w3"].T).reshape(a2.shape)
        d = _pool_retour(d, c2) * (z2 > 0)
        d, g["w2"], g["b2"] = _conv_retour(a1, p["w2"], d)
        d = _pool_retour(d, c1) * (z1 > 0)
        _, g["w1"], g["b1"] = _conv_retour(x, p["w1"], d)
        return g

    def _augmenter(self, x, rng):
        """Contraste et bruit seulement : une translation déplacerait l'iris par rapport aux coins de
        l'œil, c'est-à-dire le signal lui-même."""
        gain = rng.uniform(0.85, 1.15, (len(x), 1, 1, 1)).astype(np.float32)
        return x * gain + rng.normal(0, 0.05, x.shape).astype(np.float32)

    def fit(self, x, y, poids=None):
        rng = np.random.default_rng(self.graine)
        entree = self._entree(x)
        y = np.asarray(y, dtype=np.float32)
        self.y_mu, self.y_sd = float(y.mean()), float(max(y.std(), 1e-6))
        yn = (y - self.y_mu) / self.y_sd
        w = np.ones(len(y), np.float32) if poids is None else np.asarray(poids, np.float32)
        w = w / w.mean()
        self._init(entree, rng)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        t = 0
        for _ in range(self.epoques):
            ordre = rng.permutation(len(y))
            for i in range(0, len(y), self.lot):
                idx = ordre[i:i + self.lot]
                xb = self._augmenter(entree[idx], rng) if self.augmenter else entree[idx]
                pred, cache = self._avant(xb)
                d = 2 * w[idx] * (pred - yn[idx]) / len(idx)
                grads = self._arriere(d.astype(np.float32), cache)
                t += 1
                for k, gk in grads.items():
                    gk = gk + self.decroissance * self.params[k]
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v2[k] = 0.999 * v2[k] + 0.001 * gk * gk
                    mh, vh = m[k] / (1 - 0.9 ** t), v2[k] / (1 - 0.999 ** t)
                    self.params[k] -= (self.pas * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return self

    def predict(self, x):
        out = [self._avant(self._entree(x[i:i + 256]))[0] for i in range(0, len(x), 256)]
        return np.concatenate(out) * self.y_sd + self.y_mu if out else np.empty(0)
