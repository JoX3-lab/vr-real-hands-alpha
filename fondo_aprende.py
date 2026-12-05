# -*- coding: utf-8 -*-
"""Fondo que APRENDE poco a poco.

En vez de medir el fondo una vez y quedarse con eso, se guarda un mapa de "cubitos" de 2 cm (en el sistema del
volante, asi vale para otras sesiones) con dos contadores:
- veces VISTO: una medida de las camaras encontro algo en ese cubito.
- veces VACIO: una medida miro a traves de ese cubito y vio algo mas lejos (alli no hay nada: era ruido o se movio).
Un cubito se oculta cuando se ha visto varias veces y casi nunca vacio. Cada pocos segundos, en un hilo de prioridad
baja y solo con el procesador (la grafica la necesita el juego), se hace una medida mas: con el tiempo y moviendo
un poco la cabeza se rellenan los huecos y se borra el ruido. Nada cerca de una mano cuenta como fondo.

Ademas, cada cubito recuerda COMO SE VE (su brillo, relativo al de la imagen, y cuanto suele variar). Con eso, en
cada imagen se puede saber si delante de un trozo de fondo hay algo nuevo (una mano): si no se parece a lo de
siempre, hay algo delante. Asi la mano se ve entera aunque la deteccion de manos vaya con retraso.
"""
import numpy as np

VOX = 0.02                     # tamano del cubito (m)
_OFF = 1 << 20                 # para meter 3 enteros con signo en un int64
TOPE = 12.0                    # los contadores no pasan de aqui: asi tambien puede "olvidar" si algo cambia (~6 medidas)
DEV0 = 0.12                    # variacion de brillo supuesta para un cubito visto una sola vez (relativa)


def _clave(q):
    q = q.astype(np.int64) + _OFF
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


class MapaFondo:
    CAMPOS = ("claves", "centro", "visto", "vacio", "brillo", "dev")

    def __init__(self):
        self.claves = np.zeros(0, np.int64)               # ordenadas
        self.centro = np.zeros((0, 3), np.float32)        # posicion media de lo visto en el cubito (sistema del volante)
        self.visto = np.zeros(0, np.float32)
        self.vacio = np.zeros(0, np.float32)
        self.brillo = np.zeros(0, np.float32)             # brillo medio relativo (NaN = no se sabe todavia)
        self.dev = np.zeros(0, np.float32)                # cuanto varia ese brillo (pantallas que cambian: mucho)
        self.n_medidas = 0

    def __len__(self):
        return len(self.claves)

    def _quedarse(self, sel):
        for c in self.CAMPOS:
            setattr(self, c, getattr(self, c)[sel])

    # ------------------------------------------------------------------ aprender
    def anadir(self, X_local, distancia_vista=None, V=None, manos_local=(), brillo=None):
        """Una medida mas. X_local: puntos vistos por detras del aro (sistema del volante). distancia_vista: funcion
        (de fondo.Profundidad.medir) para saber que cubitos viejos se ven 'a traves'. V: volante en el mundo.
        manos_local: puntos de las manos (sistema del volante): cerca de ellas no se aprende nada.
        brillo: brillo relativo de cada punto de X_local (o None)."""
        self.n_medidas += 1
        if brillo is not None and len(brillo) != len(X_local):
            brillo = None
        if len(X_local) and len(manos_local):
            M = np.vstack(manos_local)
            lejos = np.ones(len(X_local), bool)
            for i in range(0, len(M), 8):                    # por trozos: poca memoria
                d = np.min(np.linalg.norm(X_local[:, None, :] - M[None, i:i + 8, :], axis=2), axis=1)
                lejos &= d > 0.10
            X_local = X_local[lejos]
            if brillo is not None:
                brillo = brillo[lejos]
        # 1) lo que ya se conocia y ahora se ve a traves (mas lejos): vacio
        if distancia_vista is not None and V is not None and len(self.claves):
            Xw = self.centro.astype(np.float64) @ V[:3, :3].T + V[:3, 3]
            z, Zm = distancia_vista(Xw)
            a_traves = np.isfinite(Zm) & (Zm > z * 1.12 + 0.04)   # una mano delante da MENOS distancia: no vacia nada
            self.vacio[a_traves] = np.minimum(self.vacio[a_traves] + 1.0, TOPE)
        if not len(X_local):
            return
        # 2) lo visto ahora: un voto por cubito y medida (no por punto)
        q = np.floor(X_local / VOX)
        k = _clave(q)
        ku, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float32)
        c = np.stack([np.bincount(inv, X_local[:, j]) for j in range(3)], 1).astype(np.float32) / n[:, None]
        if brillo is not None:
            b = (np.bincount(inv, brillo.astype(np.float64)) / n).astype(np.float32)
        else:
            b = np.full(len(ku), np.nan, np.float32)
        pos = np.searchsorted(self.claves, ku)
        existe = (pos < len(self.claves)) & (self.claves[np.minimum(pos, len(self.claves) - 1)] == ku) if len(self.claves) else np.zeros(len(ku), bool)
        pe = pos[existe]
        self.visto[pe] = np.minimum(self.visto[pe] + 1.0, TOPE)
        self.vacio[pe] = np.maximum(self.vacio[pe] - 0.5, 0.0)       # visto otra vez: perdona un poco
        w = (1.0 / np.minimum(self.visto[pe], 8.0))[:, None]
        self.centro[pe] = self.centro[pe] * (1 - w) + c[existe] * w
        # brillo: media que se va actualizando (y cuanto se aparta cada vez = lo que suele variar)
        be = b[existe]; ya = self.brillo[pe]
        nuevo_b = np.isfinite(be) & ~np.isfinite(ya)
        self.brillo[pe[nuevo_b]] = be[nuevo_b]; self.dev[pe[nuevo_b]] = DEV0
        act = np.isfinite(be) & np.isfinite(ya)
        if act.any():
            a = np.maximum(w[act, 0], 0.25)
            pa = pe[act]
            self.dev[pa] = self.dev[pa] * (1 - a) + a * np.abs(be[act] - self.brillo[pa])
            self.brillo[pa] = self.brillo[pa] * (1 - a) + a * be[act]
        if (~existe).any():
            nn = int((~existe).sum())
            self.claves = np.concatenate([self.claves, ku[~existe]])
            self.centro = np.concatenate([self.centro, c[~existe]])
            self.visto = np.concatenate([self.visto, np.ones(nn, np.float32)])
            self.vacio = np.concatenate([self.vacio, np.zeros(nn, np.float32)])
            self.brillo = np.concatenate([self.brillo, b[~existe]])
            self.dev = np.concatenate([self.dev, np.full(nn, DEV0, np.float32)])
            self._quedarse(np.argsort(self.claves, kind="stable"))
        # 3) limpieza: ruido que no se repite o que se ha visto vacio muchas veces
        fuera = (self.vacio >= self.visto + 3) | ((self.visto <= 1) & (self.vacio >= 1))
        if self.n_medidas % 10 == 0:                         # de vez en cuando: lo visto una sola vez hace mucho
            fuera |= (self.visto <= 1) & (self.n_medidas > 20)
        if fuera.any():
            self._quedarse(~fuera)

    # ------------------------------------------------------------------ usar
    def _sel(self, minimo):
        return (self.visto >= minimo) & (self.visto >= 2.0 * self.vacio + 1.0)

    def fondo(self, minimo=2.0):
        """Puntos (sistema del volante) que se ocultan: vistos al menos 'minimo' veces y mucho mas vistos que vacios."""
        return self.centro[self._sel(minimo)].astype(np.float64)

    def aspecto(self, minimo=2.0):
        """Para los mismos puntos que fondo(): (brillo relativo, variacion) en un array Nx2 (NaN = no se sabe)."""
        s = self._sel(minimo)
        return np.stack([self.brillo[s], self.dev[s]], 1).astype(np.float32)

    def con_brillo(self):
        """Parte de los cubitos de los que ya se sabe como se ven (0-1)."""
        return float(np.isfinite(self.brillo).mean()) if len(self.brillo) else 0.0

    def guardar(self):
        return dict(claves=self.claves, centro=self.centro, visto=self.visto, vacio=self.vacio,
                    brillo=self.brillo, dev=self.dev, n_medidas=np.array([self.n_medidas]))

    @classmethod
    def cargar(cls, z):
        m = cls()
        if "claves" in z:
            m.claves = z["claves"].astype(np.int64); m.centro = z["centro"].astype(np.float32)
            m.visto = z["visto"].astype(np.float32); m.vacio = z["vacio"].astype(np.float32)
            n = len(m.claves)
            m.brillo = z["brillo"].astype(np.float32) if "brillo" in z else np.full(n, np.nan, np.float32)
            m.dev = z["dev"].astype(np.float32) if "dev" in z else np.full(n, DEV0, np.float32)
            m.n_medidas = int(z["n_medidas"][0]) if "n_medidas" in z else 0
            m._quedarse(np.argsort(m.claves, kind="stable"))
        elif "puntos" in z and len(z["puntos"]):            # fondo del formato anterior: cuenta como visto 3 veces
            m.anadir(z["puntos"].astype(np.float64))
            m.visto[:] = 3.0
        return m


# ---------------------------------------------------------------------- saltos del seguimiento
def alinear(mapa_pts, L, arbol=None):
    """Las gafas baratas (WMR/Oasis) a veces "saltan": todo el mundo de SteamVR se mueve unos centimetros (o 30 cm) y
    el volante y el fondo guardados quedan descolocados. Para detectarlo se compara una medida nueva del fondo (L,
    puntos en el sistema del volante) con el mapa aprendido (mapa_pts): se busca el giro + desplazamiento T que mejor
    los encaja (ICP: emparejar cada punto con el mas cercano y ajustar, varias vueltas con distancias cada vez menores).
    Devuelve (T 4x4 que lleva el mapa a donde se ve ahora, distancia mediana antes, despues, puntos usados)."""
    from scipy.spatial import cKDTree
    if arbol is None:
        arbol = cKDTree(mapa_pts)
    if len(L) > 1500:                                   # con 1500 basta (~20 ms en el hilo del fondo)
        L = L[np.random.default_rng(0).choice(len(L), 1500, replace=False)]
    d0, _ = arbol.query(L, distance_upper_bound=1.0)
    d0 = float(np.median(np.minimum(d0, 1.0)))
    R = np.eye(3); t = np.zeros(3); n = 0
    for lim in (0.30, 0.20, 0.12, 0.08, 0.05, 0.05, 0.04):
        Q = L @ R.T + t                                     # medida movida hacia el mapa
        d, i = arbol.query(Q, distance_upper_bound=lim)
        ok = np.isfinite(d)
        n = int(ok.sum())
        if n < 80:
            break
        a = Q[ok]; b = mapa_pts[i[ok]]
        ca = a.mean(0); cb = b.mean(0)
        U, _s, Wt = np.linalg.svd((a - ca).T @ (b - cb))
        Ri = (U @ Wt).T
        if np.linalg.det(Ri) < 0:
            Wt[-1] *= -1; Ri = (U @ Wt).T
        R = Ri @ R; t = Ri @ t + cb - Ri @ ca
    d1, _ = arbol.query(L @ R.T + t, distance_upper_bound=1.0)
    d1 = float(np.median(np.minimum(d1, 1.0)))
    S = np.eye(4); S[:3, :3] = R; S[:3, 3] = t               # medida -> mapa
    return np.linalg.inv(S), d0, d1, n                       # mapa -> medida
