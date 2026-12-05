# -*- coding: utf-8 -*-
"""Fondo: con las dos camaras de las gafas (estereo) se mide la distancia y se oculta lo que este por detras del volante.

Como funciona:
1. Las dos imagenes (ojo de pez) se "rectifican": se reproyectan a dos camaras virtuales paralelas, de modo que un
   mismo punto aparece en la misma fila en las dos. Solo se puede medir donde las dos camaras ven lo mismo (el centro).
2. OpenCV (StereoSGBM) busca cada punto de una imagen en la otra: el desplazamiento (disparidad) da la distancia.
3. Para cada zona se decide "cerca" o "lejos" del limite. Donde no se puede medir (zonas lisas y oscuras) se rellena
   con lo que hay alrededor; fuera de la zona comun de las dos camaras no se oculta nada.
4. El resultado se pasa a la imagen original de cada camara para multiplicar la transparencia de la capa.

Autocalibracion: los datos de lente de SteamVR/Oasis no son lo bastante exactos para esto (las filas no coincidian
por 5-8 pixeles). Al activar la profundidad, se buscan puntos iguales en las dos camaras durante unos segundos y se
ajusta el modelo de lente de cada camara y el giro entre ellas. Se guarda en calibracion_estereo.json y en las
siguientes veces solo se comprueba. Funciona con cualquier visor: solo hace falta mirar algo con detalle (escritorio,
pantallas) unos segundos con la profundidad activada.
"""
import os, json, time, threading
import numpy as np
import cv2
from base import log, EXTR

from base import AQUI                        # carpeta del programa (o del .exe)
FICHERO_CAL = os.path.join(AQUI, "calibracion_estereo.json")
if not os.path.exists(FICHERO_CAL) and os.path.exists(os.path.join(os.path.dirname(AQUI), "calibracion_estereo.json")):
    FICHERO_CAL_LEER = os.path.join(os.path.dirname(AQUI), "calibracion_estereo.json")   # la de la version de pruebas
else:
    FICHERO_CAL_LEER = FICHERO_CAL

# modelo de partida (el que usa el resto del programa): ojo de pez equidistante, f=293, centro (320,240)
BASE = dict(f0=293.0, k0=0.0, cy0=240.0, f1=293.0, k1=0.0, cy1=240.0, roll=0.0, yaw=0.0)
CX = 320.0

def rodr(w):
    w = np.asarray(w, float); th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def camaras(cal):
    """(f, cy, k, R) de cada camara. R lleva direcciones del sistema de la camara al de la cabeza."""
    R1 = rodr([0.0, cal["yaw"], cal["roll"]]) @ EXTR[1][0]
    return {0: (cal["f0"], cal["cy0"], cal["k0"], EXTR[0][0]), 1: (cal["f1"], cal["cy1"], cal["k1"], R1)}

def rayos(uv, f, cy, k, R):
    """Pixeles (N,2) de la imagen original -> direcciones en la cabeza. Lente: r = f (th + k th^3)."""
    x = (uv[:, 0] - CX) / f; y = -(uv[:, 1] - cy) / f; rd = np.hypot(x, y)
    th = rd.copy()
    for _ in range(6):
        th = th - (th + k * th ** 3 - rd) / (1 + 3 * k * th ** 2)
    s = np.where(rd > 1e-9, np.sin(th) / np.maximum(rd, 1e-9), 1.0)
    return np.stack([x * s, y * s, -np.cos(th)], 1) @ R.T

def proyectar(dc, f, cy, k):
    """Direcciones en el sistema de la camara (N,3) -> pixeles de la imagen original y angulo con el eje."""
    dx, dy, dz = dc[:, 0], dc[:, 1], dc[:, 2]
    rxy = np.hypot(dx, dy); th = np.arctan2(rxy, -dz)
    r = f * (th + k * th ** 3)
    s = np.where(rxy > 1e-9, r / np.maximum(rxy, 1e-9), f)
    return CX + dx * s, cy - dy * s, th

def _residuos(p, u0, u1, Bn):
    cal = dict(zip(("f0", "k0", "cy0", "f1", "k1", "cy1", "roll"), p)); cal["yaw"] = 0.0
    C = camaras(cal)
    d0 = rayos(u0, *C[0]); d1 = rayos(u1, *C[1])
    n = np.cross(Bn[None, :], d0); n /= np.linalg.norm(n, axis=1, keepdims=True)
    r = np.sum(n * d1, 1) / np.linalg.norm(d1, axis=1)          # cuanto se sale d1 del plano epipolar (seno)
    reg = np.array([(p[0] - 293) / 30, (p[3] - 293) / 30, p[1], p[4]]) * 0.002
    return np.r_[r, reg] * 293.0                                # aprox. en pixeles

def _distancias(cal, u0, u1):
    C = camaras(cal)
    d0 = rayos(u0, *C[0]); d1 = rayos(u1, *C[1])
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True); d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    o0 = EXTR[0][1]; o1 = EXTR[1][1]; w = o0 - o1
    b = np.sum(d0 * d1, 1); d = d0 @ w; e = d1 @ w
    return (b * e - d) / (1 - b * b + 1e-12)

def calidad_cal(cal, u0, u1):
    """Fraccion de parejas de puntos a menos de 1,5 pixeles de su fila con esta calibracion, y error tipico (px)."""
    B = EXTR[1][1] - EXTR[0][1]; Bn = B / np.linalg.norm(B)
    R1 = rodr([0.0, cal["yaw"], cal["roll"]]) @ EXTR[1][0]
    d0 = rayos(u0, cal["f0"], cal["cy0"], cal["k0"], EXTR[0][0]); d1 = rayos(u1, cal["f1"], cal["cy1"], cal["k1"], R1)
    n = np.cross(Bn[None, :], d0); n /= np.linalg.norm(n, axis=1, keepdims=True)
    r = np.abs(np.sum(n * d1, 1) / np.linalg.norm(d1, axis=1)) * 293.0
    buenos = r[r < 4.0]                                         # mediana sin contar parejas equivocadas
    return float(np.mean(r < 1.5)), float(np.median(buenos)) if len(buenos) else 99.0

def ajustar(u0, u1):
    """Calcula la calibracion a partir de parejas de puntos. Devuelve (cal, fraccion_buena, mediana_px) o None."""
    from scipy.optimize import least_squares
    B = EXTR[1][1] - EXTR[0][1]; Bn = B / np.linalg.norm(B)
    p0 = np.array([293.0, 0.0, 240.0, 293.0, 0.0, 240.0, 0.0])
    lim = ([200, -0.5, 180, 200, -0.5, 180, -0.2], [400, 0.5, 300, 400, 0.5, 300, 0.2])
    r = np.abs(_residuos(p0, u0, u1, Bn)[:len(u0)])
    ok = r < 15
    if ok.sum() < 300:
        return None
    p = p0.copy()
    for tope in (6.0, 4.0, 2.5):
        sol = least_squares(_residuos, p, args=(u0[ok], u1[ok], Bn), loss="soft_l1", f_scale=1.0, bounds=lim, max_nfev=200)
        p = sol.x
        r = np.abs(_residuos(p, u0, u1, Bn)[:len(u0)]); ok = r < tope
    cal = dict(zip(("f0", "k0", "cy0", "f1", "k1", "cy1", "roll"), [float(v) for v in p])); cal["yaw"] = 0.0
    # Escala: el giro "yaw" no se ve en las filas pero cambia las distancias. Se ajusta para que las distancias
    # coincidan (en la mediana) con el modelo original de SteamVR, que da bien el tamano real (volante de 28 cm).
    bien = r < 1.5
    if bien.sum() < 200:
        return None
    ua, ub = u0[bien], u1[bien]
    s_ref = _distancias(BASE, ua, ub)
    sel = (s_ref > 0.25) & (s_ref < 2.0)
    if sel.sum() > 100:
        def res_esc(w):
            c = dict(cal); c["yaw"] = float(w[0])
            return np.log(np.maximum(_distancias(c, ua[sel], ub[sel]), 1e-3) / s_ref[sel])
        sol = least_squares(res_esc, [0.0], loss="soft_l1", f_scale=0.1, bounds=([-0.3], [0.3]))
        cal["yaw"] = float(sol.x[0])
    frac, med = calidad_cal(cal, u0, u1)
    return cal, frac, med

class Profundidad:
    W, H, FR, ND = 384, 272, 140.0, 64          # camaras virtuales rectificadas (pequenas: rapido)
    CELDA = 4

    def __init__(self):
        self.lock = threading.Lock()
        self.cal = dict(BASE); self.cal_de_fichero = False
        try:
            with open(FICHERO_CAL_LEER, "r", encoding="utf-8") as f:
                c = json.load(f)
            if all(k in c for k in BASE):
                self.cal = {k: float(c[k]) for k in BASE}; self.cal_de_fichero = True
        except Exception:
            pass
        # estados: "comprobando" (hay fichero), "calibrando", "lista", "fallo"
        self.estado = "comprobando" if self.cal_de_fichero else "calibrando"
        self.listo = False
        self.muestras = []; self.n_fotos = 0; self.t_muestra = 0.0; self.ocupado = False; self.t_reintento = 0.0
        self.trabajo = None
        self.sg = [self._sgbm(), self._sgbm()]
        self.clahe = [cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)) for _ in range(2)]
        self.clahe_m = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.sift = None
        self.suave = [None, None]
        self.ultimo_d = [None, None]; self.ultimo = None; self.n_img = 0
        self.t_foto = time.time() + 4.0; self.n_fotos_dep = 0
        from concurrent.futures import ThreadPoolExecutor
        from manos import prioridad_baja
        self.hilos = ThreadPoolExecutor(max_workers=2, initializer=prioridad_baja)
        self.hilo_cal = ThreadPoolExecutor(max_workers=1, initializer=prioridad_baja)
        self.t_calc = 0.0; self.n_calc = 0; self.t_info = time.time()
        self._construir(self.cal)
        log("Profundidad: %s (calibracion %s)." % ("comprobando la calibracion guardada" if self.cal_de_fichero else
                                                  "calibrando: mira unos segundos algo con detalle (escritorio, pantallas) moviendo un poco la cabeza",
                                                  "guardada" if self.cal_de_fichero else "nueva"))

    def _sgbm(self):
        b = 7
        return cv2.StereoSGBM_create(minDisparity=0, numDisparities=self.ND, blockSize=b, P1=8 * b * b, P2=32 * b * b,
                                     uniquenessRatio=5, speckleWindowSize=60, speckleRange=2, disp12MaxDiff=1,
                                     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    # ------------------------------------------------------------ geometria
    def _construir(self, cal):
        W, H, FR = self.W, self.H, self.FR
        C = camaras(cal)
        o0 = EXTR[0][1]; o1 = EXTR[1][1]; x = o1 - o0; B = float(np.linalg.norm(x)); x = x / B
        z = (C[0][3][:, 2] + C[1][3][:, 2]) / 2; z = z - x * (z @ x); z /= np.linalg.norm(z); y = np.cross(z, x)
        Rr = np.stack([x, y, z], 1)                       # ejes de las camaras virtuales (en la cabeza)
        U, V = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        r = np.stack([(U - W / 2) / FR, -(V - H / 2) / FR, -np.ones_like(U)], -1).reshape(-1, 3)
        rect = []; ok_r = []
        for ci in (0, 1):
            f, cy, k, R = C[ci]
            mx, my, th = proyectar((r @ Rr.T) @ R, f, cy, k)
            ok = (th < 1.35) & (mx >= 1) & (mx <= 638) & (my >= 1) & (my <= 478)
            rect.append((mx.reshape(H, W).astype(np.float32), my.reshape(H, W).astype(np.float32)))
            ok_r.append(ok.reshape(H, W))
        comun = (ok_r[0] & ok_r[1]).astype(np.uint8)
        comun = cv2.erode(comun, np.ones((9, 9), np.uint8))            # sin el borde (ahi la busqueda falla)
        # de la imagen original (a media resolucion, 320x240) a las camaras virtuales
        u, v = np.meshgrid(np.arange(320) * 2 + 1.0, np.arange(240) * 2 + 1.0)
        uv = np.stack([u.ravel(), v.ravel()], 1)
        inv = []
        for ci in (0, 1):
            f, cy, k, R = C[ci]
            d = rayos(uv, f, cy, k, R) @ Rr                  # direccion en el sistema rectificado
            dz = np.minimum(d[:, 2], -1e-6)
            ix = W / 2 + FR * d[:, 0] / -dz; iy = H / 2 - FR * d[:, 1] / -dz
            malo = d[:, 2] > -0.05
            ix[malo] = -100; iy[malo] = -100
            inv.append((ix.reshape(240, 320).astype(np.float32), iy.reshape(240, 320).astype(np.float32)))
        norma = np.linalg.norm(r, axis=1).reshape(H, W).astype(np.float32)   # distancia real = Z * norma
        cw, ch = W // self.CELDA, H // self.CELDA
        comun_c = cv2.resize(comun.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.5
        with self.lock:
            self.rect = rect; self.comun = comun.astype(bool); self.inv = inv; self.B = B
            self.norma_c = cv2.resize(norma, (cw, ch), interpolation=cv2.INTER_AREA)
            self.norma = norma; self.comun_c = comun_c
            # direcciones (en la cabeza) de cada celda de la camara virtual izquierda, con Z = -1: para el plano de corte
            rc = np.stack([(np.arange(cw)[None, :].repeat(ch, 0) + 0.5) * self.CELDA, (np.arange(ch)[:, None].repeat(cw, 1) + 0.5) * self.CELDA], -1)
            rr = np.stack([(rc[..., 0] - W / 2) / FR, -(rc[..., 1] - H / 2) / FR, -np.ones((ch, cw))], -1).reshape(-1, 3)
            self.rayos_c = (rr @ Rr.T).astype(np.float64); self.o0 = o0.astype(np.float64)
            self.Rr = Rr.astype(np.float64)
        self.suave = [None, None]

    # ------------------------------------------------------------ autocalibracion
    def alimentar(self, frame):
        """Se llama con cada imagen. Mientras haga falta, toma una muestra cada 0,4 s y la procesa en segundo plano."""
        if self.estado in ("lista",) or self.ocupado:
            return
        ahora = time.time()
        if self.estado == "fallo" and ahora < self.t_reintento:
            return
        if self.estado == "fallo":
            self.estado = "calibrando"; self.muestras = []; self.n_fotos = 0
        if ahora - self.t_muestra < 0.4:
            return
        self.t_muestra = ahora; self.ocupado = True
        self.hilo_cal.submit(self._muestra, frame.copy())

    def _muestra(self, frame):
        try:
            if self.sift is None:
                self.sift = cv2.SIFT_create(1500, contrastThreshold=0.01)
            a = self.clahe_m.apply(frame[:, :640]); b = self.clahe_m.apply(frame[:, 640:])
            k1, d1 = self.sift.detectAndCompute(a, None); k2, d2 = self.sift.detectAndCompute(b, None)
            if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
                return
            ms = cv2.BFMatcher().knnMatch(d1, d2, k=2)
            g = [m[0] for m in ms if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(g) < 15:
                return
            u0 = np.array([k1[m.queryIdx].pt for m in g]); u1 = np.array([k2[m.trainIdx].pt for m in g])
            self.muestras.append((u0, u1)); self.n_fotos += 1
            U0 = np.vstack([m[0] for m in self.muestras]); U1 = np.vstack([m[1] for m in self.muestras])
            if self.estado == "comprobando" and self.n_fotos >= 5:
                frac, med = calidad_cal(self.cal, U0, U1)
                if frac >= 0.40:
                    log("Profundidad: calibracion guardada comprobada (%.0f %% de puntos alineados, %.2f px). Lista." % (100 * frac, med))
                    self.estado = "lista"; self.listo = True; self.muestras = []
                else:
                    # puede ser solo que se miraba algo oscuro o muy cerca: se sigue con la guardada (no se recalibra sola)
                    log("Profundidad: la comprobacion salio regular (%.0f %% alineados); se usa igualmente la calibracion guardada." % (100 * frac))
                    self.estado = "lista"; self.listo = True; self.muestras = []
            elif self.estado == "calibrando" and (len(U0) >= 2500 and self.n_fotos >= 12 or self.n_fotos >= 60):
                t = time.time()
                res = ajustar(U0, U1)
                en_limite = res is not None and (min(res[0]["f0"], res[0]["f1"]) < 205 or max(res[0]["f0"], res[0]["f1"]) > 395
                                                 or max(abs(res[0]["k0"]), abs(res[0]["k1"])) > 0.45)
                if res is not None and res[1] >= 0.42 and res[2] < 1.5 and not en_limite:
                    cal, frac, med = res
                    log("Profundidad: calibrada en %.1f s con %d parejas de puntos (%.0f %% alineados, %.2f px): %s" %
                        (time.time() - t, len(U0), 100 * frac, med, {k: round(v, 4) for k, v in cal.items()}))
                    self._construir(cal); self.cal = cal
                    try:
                        with open(FICHERO_CAL, "w", encoding="utf-8") as f:
                            json.dump(cal, f, indent=1)
                    except Exception as e:
                        log("Profundidad: no se pudo guardar la calibracion:", repr(e))
                    self.estado = "lista"; self.listo = True; self.muestras = []
                else:
                    log("Profundidad: no se pudo calibrar (%s). Se reintenta en 20 s: mira algo con detalle (pantallas, escritorio)." %
                        ("pocos puntos" if res is None else "%.0f %% alineados, %.2f px" % (100 * res[1], res[2])))
                    self.estado = "fallo"; self.t_reintento = time.time() + 20; self.muestras = []; self.n_fotos = 0
        except Exception as e:
            log("Profundidad: error en la calibracion:", repr(e))
            self.estado = "fallo"; self.t_reintento = time.time() + 30; self.muestras = []; self.n_fotos = 0
        finally:
            self.ocupado = False

    # ------------------------------------------------------------ calculo por imagen
    def _lado(self, ci, img_a, img_b, dthr_c):
        """Disparidad con la camara ci como referencia y mapa de 'cerca' (0-255) en la imagen original (320x240)."""
        sg = self.sg[ci]
        if ci == 0:
            D = sg.compute(img_a, img_b)
        else:                                                 # derecha como referencia: se voltean las dos
            D = cv2.flip(sg.compute(cv2.flip(img_b, 1), cv2.flip(img_a, 1)), 1)
        d = D.astype(np.float32) * (1.0 / 16.0)
        self.ultimo_d[ci] = d
        val = (d > 0.5) & self.comun
        cw, ch = self.W // self.CELDA, self.H // self.CELDA
        dthr = cv2.resize(dthr_c, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        cerca = cv2.resize((val & (d >= dthr)).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
        lejos = cv2.resize((val & (d < dthr)).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
        tot = cerca + lejos
        conocido = tot > 0.06
        p = np.where(conocido, cerca / np.maximum(tot, 1e-6), 1.0)
        p8 = np.clip(p * 255 + 0.5, 0, 255).astype(np.uint8)
        hueco = (self.comun_c & ~conocido).astype(np.uint8)
        if hueco.any():
            p8 = cv2.inpaint(p8, hueco, 4, cv2.INPAINT_TELEA)    # zonas lisas: lo que haya alrededor
        p8[~self.comun_c] = 255                                     # fuera de la zona comun: no se oculta
        p8 = cv2.GaussianBlur(p8, (3, 3), 0)
        full = cv2.resize(p8, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        ix, iy = self.inv[ci]
        return cv2.remap(full, ix, iy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    def calcular(self, frame, distancia_m, plano=None):
        """Devuelve [cerca_cam0, cerca_cam1]: 0 = lejos (ocultar), 255 = cerca (mostrar), en 320x240 por camara.
        Se calcula una imagen si y otra no (la otra reutiliza el ultimo resultado): la mitad de trabajo."""
        self.n_img += 1
        if plano is None and self.ultimo is not None and self.n_img % 2 == 0 and abs(distancia_m - self.ultima_dist) < 1e-6:
            return self.ultimo
        self.ultima_dist = distancia_m
        t = time.time()
        with self.lock:
            rect = self.rect; norma_c = self.norma_c; B = self.B
        rl = self.clahe[0].apply(cv2.remap(frame[:, :640], rect[0][0], rect[0][1], cv2.INTER_LINEAR))
        rr = self.clahe[1].apply(cv2.remap(frame[:, 640:], rect[1][0], rect[1][1], cv2.INTER_LINEAR))
        if plano is not None:
            # limite = el plano (aro desplazado hacia atras): para cada celda, profundidad Z a la que lo cruza su rayo
            n_h, p_h = plano
            with self.lock:
                rays = self.rayos_c; o0 = self.o0
            den = rays @ n_h
            Z = np.where(np.abs(den) > 1e-6, ((p_h - o0) @ n_h) / np.where(np.abs(den) > 1e-6, den, 1.0), -1.0)
            dthr_c = np.where(Z > 0.05, self.FR * B / np.maximum(Z, 0.05), 0.0).reshape(norma_c.shape).astype(np.float32)
        else:
            dthr_c = (self.FR * B * norma_c / max(distancia_m, 0.1)).astype(np.float32)
            if distancia_m <= 0.1:                              # sin limite real
                dthr_c[:] = 0
        f0 = self.hilos.submit(self._lado, 0, rl, rr, dthr_c)
        f1 = self.hilos.submit(self._lado, 1, rl, rr, dthr_c)
        res = []
        for i, f in enumerate((f0, f1)):
            m = f.result().astype(np.float32)
            if self.suave[i] is None or self.suave[i].shape != m.shape:
                self.suave[i] = m
            else:
                cv2.accumulateWeighted(m, self.suave[i], 0.6)       # quita parpadeo sin retrasar mucho las manos
            res.append(np.clip(self.suave[i] + 0.5, 0, 255).astype(np.uint8))
        self.t_calc += time.time() - t; self.n_calc += 1
        self.ultimo = res
        if False and time.time() > self.t_foto and self.n_fotos_dep < 6:
            self.t_foto = time.time() + 10.0
            try:
                self._foto_depuracion(frame, rl, rr, res, distancia_m)
            except Exception as e:
                log("Profundidad: no se pudo guardar la imagen de diagnostico:", repr(e))
        if time.time() - self.t_info > 30:
            log("Profundidad: %.1f ms por imagen de media." % (1000 * self.t_calc / max(self.n_calc, 1)))
            self.t_calc = 0.0; self.n_calc = 0; self.t_info = time.time()
        return res

    def _foto_depuracion(self, frame, rl, rr, res, distancia_m):
        """Guarda en capturas/profundidad_N.png lo que ve el programa: imagenes rectificadas, distancias y lo que oculta."""
        carpeta = os.path.join(AQUI, "capturas"); os.makedirs(carpeta, exist_ok=True)
        def color(d):
            v = cv2.applyColorMap(np.clip(d * 255.0 / self.ND, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            v[(d <= 0.5) | ~self.comun] = 0
            return v
        g = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
        f1 = np.hstack([g(rl), g(rr)])
        f2 = np.hstack([color(self.ultimo_d[0]), color(self.ultimo_d[1])])
        fil = []
        for ci in (0, 1):
            im = cv2.resize(frame[:, ci * 640:(ci + 1) * 640], (self.W, self.H)).astype(np.float32)
            n = cv2.resize(res[ci], (self.W, self.H)).astype(np.float32) / 255.0
            fil.append(cv2.merge((im * n, im * n, np.maximum(im, (1 - n) * 160))).astype(np.uint8))
        f3 = np.hstack(fil)
        img = np.vstack([f1, f2, f3])
        cv2.putText(img, "limite %.0f cm (disparidad en el centro %.1f px)" % (distancia_m * 100, self.FR * self.B / max(distancia_m, 0.1)),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        ruta = os.path.join(carpeta, "profundidad_%d.png" % self.n_fotos_dep)
        cv2.imwrite(ruta, img); self.n_fotos_dep += 1
        log("Profundidad: imagen de diagnostico guardada (%s), limite %.0f cm." % (os.path.basename(ruta), distancia_m * 100))

    # ------------------------------------------------------------ medir el fondo UNA vez (puntos 3D fijos)
    def puntos_detras(self, frame, plano, H_img, paso=2):
        """Mide la distancia de lo que se ve (camara izquierda como referencia) y devuelve, en el MUNDO, los puntos que
        estan por detras del plano de corte (Nx3). Se usa unas pocas veces: despues esos puntos se quedan fijos."""
        with self.lock:
            rect = self.rect; B = self.B
        rl0 = cv2.remap(frame[:, :640], rect[0][0], rect[0][1], cv2.INTER_LINEAR)     # sin contraste: el brillo real
        rl = self.clahe[0].apply(rl0)
        rr = self.clahe[1].apply(cv2.remap(frame[:, 640:], rect[1][0], rect[1][1], cv2.INTER_LINEAR))
        d = self.sg[0].compute(rl, rr).astype(np.float32) * (1.0 / 16.0)
        self.ultimo_bruto = d                                     # sin rellenar: para el fondo que aprende
        H, W = d.shape
        val = (d > 1.0) & self.comun
        # zonas lisas u oscuras (mesa, teclado) casi no dan medida: se rellenan con la distancia de alrededor
        q = 4
        suma = cv2.resize(np.where(val, d, 0).astype(np.float32), (W // q, H // q), interpolation=cv2.INTER_AREA)
        cuenta = cv2.resize(val.astype(np.float32), (W // q, H // q), interpolation=cv2.INTER_AREA)
        dq = np.where(cuenta > 0.15, suma / np.maximum(cuenta, 1e-6), 0).astype(np.float32)
        hueco = ((cuenta <= 0.15) & (cv2.resize(self.comun.astype(np.uint8), (W // q, H // q), interpolation=cv2.INTER_NEAREST) > 0)).astype(np.uint8)
        if hueco.any() and (cuenta > 0.15).any():
            esc = 255.0 / max(float(dq.max()), 1.0)
            d8 = cv2.inpaint(np.clip(dq * esc, 0, 255).astype(np.uint8), hueco, 5, cv2.INPAINT_TELEA)
            dq = np.where(hueco > 0, d8.astype(np.float32) / esc, dq)
        dl = cv2.resize(dq, (W, H), interpolation=cv2.INTER_LINEAR)
        d = np.where(val, d, dl)
        vv, uu = np.mgrid[0:H:paso, 0:W:paso]
        dd = d[vv, uu]
        ok = (dd > 1.0) & self.comun[vv, uu]
        # brillo de cada punto relativo al de la imagen (asi no depende de la exposicion automatica de la camara)
        ref = max(float(np.median(rl0[self.comun])) if self.comun.any() else float(np.median(rl0)), 4.0)
        br = rl0[vv[ok], uu[ok]].astype(np.float32) / ref
        uu = uu[ok].astype(np.float64); vv = vv[ok].astype(np.float64); dd = dd[ok].astype(np.float64)
        Z = self.FR * B / dd
        dirs = np.stack([(uu + 0.5 - W / 2) / self.FR, -(vv + 0.5 - H / 2) / self.FR, -np.ones_like(uu)], 1)
        with self.lock:
            o0 = self.o0
            Rr = self.Rr
        X = o0[None, :] + (dirs @ Rr.T) * Z[:, None]           # en el sistema de la cabeza (en el momento de la imagen)
        n_h, p_h = plano
        detras = (X - p_h[None, :]) @ n_h < 0                     # al otro lado del plano (n apunta al piloto)
        lejos = Z < 3.0                                           # mas alla de 3 m no hace falta (y suele ser ruido)
        X = X[detras & lejos]
        self.ultimo_brillo = br[detras & lejos]
        return X @ H_img[:3, :3].T + H_img[:3, 3]

    def medir(self, frame, plano, H_img, paso=2):
        """Para el fondo que aprende: (puntos del mundo por detras del plano, funcion que da para puntos del mundo
        la distancia que se ve en esa direccion o NaN si no se midio). Con la segunda se 'borran' puntos viejos que
        ya no estan (se ve a traves de ellos), p. ej. si se ha movido la silla o era ruido."""
        X = self.puntos_detras(frame, plano, H_img, paso)
        with self.lock:
            B = self.B; o0 = self.o0; Rr = self.Rr; comun = self.comun
        d = self.ultimo_bruto
        Hi = np.linalg.inv(H_img)
        H, W, FR = self.H, self.W, self.FR

        def distancia_vista(Xw):
            Xh = Xw @ Hi[:3, :3].T + Hi[:3, 3]
            c = (Xh - o0[None, :]) @ Rr                          # en la camara virtual izquierda
            z = -c[:, 2]
            ok = z > 0.05
            u = np.where(ok, W / 2 + FR * c[:, 0] / np.maximum(z, 0.05), -1)
            v = np.where(ok, H / 2 - FR * c[:, 1] / np.maximum(z, 0.05), -1)
            ui = u.astype(np.int32); vi = v.astype(np.int32)
            ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            Zm = np.full(len(Xw), np.nan)
            ui = ui[ok]; vi = vi[ok]
            dd = d[vi, ui]
            buena = (dd > 1.0) & comun[vi, ui]                   # solo medidas de verdad (no los huecos rellenados)
            zz = np.full(len(dd), np.nan); zz[buena] = FR * B / dd[buena]
            Zm[ok] = zz
            return z, Zm
        return X, distancia_vista, self.ultimo_brillo

    def medible_camaras(self):
        """Para cada camara (imagen a 320x240): 255 donde las dos camaras ven lo mismo (ahi se puede medir la distancia)."""
        with self.lock:
            comun = (self.comun.astype(np.uint8) * 255); inv = self.inv
        return [cv2.remap(comun, inv[ci][0], inv[ci][1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                for ci in (0, 1)]

    def cerrar(self):
        try:
            self.hilos.shutdown(wait=False); self.hilo_cal.shutdown(wait=False)
        except Exception:
            pass
