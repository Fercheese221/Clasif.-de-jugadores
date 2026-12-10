"""Predictor de posiciones: Etapa 0 (portero vs. campo) + cascada de campo.

Ejemplo:
    predictor = PredictorPosiciones().fit(X_train, posiciones_train)
    predictor.predecir(metricas_de_un_jugador, top=3)
    predictor.guardar("modelos/predictor_A.joblib")
    predictor = PredictorPosiciones.cargar("modelos/predictor_A.joblib")

El modelo se entrena con calificaciones de EA FC (escala 0-100) y solo es válido
para métricas en esa misma escala.

Seguridad: `cargar` usa joblib (pickle). Carga únicamente archivos de confianza.
"""
import datetime
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier

from ..taxonomia import BLOQUES, MAPA_CLASE, ORDEN
from .cascada import Cascada

CLASES = ORDEN + ["Portero"]
SIN_ESCALA = {"height_cm", "weight_kg"}        # no están en escala 0-100
DESEMPATES = ("frecuencia", "orden")


class PredictorPosiciones:
    # Respaldo para modelos guardados antes de añadir el suavizado: sin suavizar.
    # (Un objeto cargado de un archivo antiguo no tiene este atributo en su estado
    # y toma este valor, de modo que sus predicciones no cambian.)
    alpha = 0.0

    def __init__(self, taxonomia="A", desempate="frecuencia", sfs_kwargs=None, seed=42, alpha=0.0):
        """
        taxonomia : "A" o "B" (agrupación de clases en bloques; ver src/taxonomia.py).
        desempate : cómo se resuelven los empates exactos de probabilidad al ordenar
            las posiciones. "frecuencia": gana la clase más frecuente en el
            entrenamiento. "orden": gana la que aparece primero en ORDEN.
        alpha : pseudo-votos del suavizado aditivo (Laplace) en los dos niveles de la
            cascada. 0 = sin suavizar. El notebook 06 recomienda 0.1. Se puede
            cambiar después del entrenamiento (predictor.alpha = 0.1) sin reentrenar.
        """
        if desempate not in DESEMPATES:
            raise ValueError(f"desempate debe ser uno de {DESEMPATES}")
        if alpha < 0:
            raise ValueError("alpha no puede ser negativo")
        self.taxonomia = taxonomia
        self.desempate = desempate
        self.alpha = alpha
        self.sfs_kwargs = dict(n_splits=3, max_features=15) if sfs_kwargs is None else dict(sfs_kwargs)
        self.seed = seed

    # ------------------------------------------------------------ entrenamiento
    def fit(self, X, posiciones, verbose=True):
        """X: DataFrame con todas las métricas (incluidas las de portero).
        posiciones: posición principal de cada jugador (p. ej. "GK", "CB", "RW")."""
        X = pd.DataFrame(X).reset_index(drop=True)
        posiciones = pd.Series(posiciones).reset_index(drop=True)

        desconocidas = set(posiciones) - set(MAPA_CLASE) - {"GK"}
        if desconocidas:
            raise ValueError(f"Posiciones desconocidas: {sorted(desconocidas)}")
        clases = posiciones.map(lambda p: "Portero" if p == "GK" else MAPA_CLASE[p])

        self.columnas_ = list(X.columns)
        self.columnas_portero_ = [c for c in X.columns if c.startswith("goalkeeping_")]
        self.columnas_campo_ = [c for c in X.columns if c not in self.columnas_portero_]
        if not self.columnas_portero_:
            raise ValueError("No hay columnas goalkeeping_* para la Etapa 0")

        es_portero = (clases == "Portero").to_numpy()

        # Etapa 0: un solo umbral sobre las métricas de portero
        self.gate_ = DecisionTreeClassifier(max_depth=1, random_state=self.seed)
        self.gate_.fit(X[self.columnas_portero_], es_portero)

        # Cascada de campo, entrenada solo con jugadores de campo
        self.cascada_ = Cascada(BLOQUES[self.taxonomia], orden_clases=ORDEN,
                                sfs_kwargs=self.sfs_kwargs, seed=self.seed)
        self.cascada_.fit(X.loc[~es_portero, self.columnas_campo_].to_numpy(float),
                          clases[~es_portero].to_numpy(),
                          nombres=self.columnas_campo_, verbose=verbose)

        # Frecuencia de cada clase (para el desempate)
        conteo = clases.value_counts()
        prior = np.array([conteo.get(c, 0) for c in CLASES], dtype=float)
        self.prior_ = prior / prior.sum()

        self.metadatos_ = {
            "taxonomia": self.taxonomia,
            "entrenado": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_jugadores": int(len(X)),
            "n_metricas": len(self.columnas_),
            "k_nivel1": int(self.cascada_.k1_),
            "bloques": {
                str(b): {"k": (None if m.k_ is None else int(m.k_)),
                         "metricas": list(getattr(m, "metricas_seleccionadas_", []))}
                for b, m in self.cascada_.nivel2_.items()
            },
            "versiones": {"sklearn": sklearn.__version__, "numpy": np.__version__},
        }
        return self

    # ---------------------------------------------------------------- entradas
    def _preparar(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, pd.Series):
            X = X.to_frame().T
        else:
            X = pd.DataFrame(X)

        faltan = [c for c in self.columnas_ if c not in X.columns]
        if faltan:
            resto = "..." if len(faltan) > 5 else ""
            raise ValueError(f"Faltan {len(faltan)} métricas: {faltan[:5]}{resto}")

        X = X[self.columnas_].apply(pd.to_numeric, errors="raise").astype(float)
        if X.isna().any().any():
            raise ValueError("Hay valores faltantes (NaN) en las métricas")

        escala = [c for c in self.columnas_ if c not in SIN_ESCALA]
        if ((X[escala] < 0) | (X[escala] > 100)).any().any():
            warnings.warn("Hay métricas fuera de la escala 0-100 con la que se entrenó el modelo; "
                          "las predicciones pueden no ser fiables.")
        return X

    # ------------------------------------------------------------ predicciones
    def predict_proba(self, X):
        """DataFrame con la probabilidad de cada clase (las 9 de campo y Portero)."""
        Xp = self._preparar(X)
        i_true = list(self.gate_.classes_).index(True)
        p_portero = self.gate_.predict_proba(Xp[self.columnas_portero_])[:, i_true]

        P_campo = self.cascada_.predict_proba(Xp[self.columnas_campo_].to_numpy(float), ruta="suave",
                                              alpha1=self.alpha, alpha2=self.alpha)
        P = np.hstack([(1.0 - p_portero)[:, None] * P_campo, p_portero[:, None]])
        return pd.DataFrame(P, index=Xp.index, columns=CLASES)

    def ranking(self, P):
        """Índices de las clases ordenadas de más a menos probable.
        Los empates exactos se resuelven según `self.desempate`."""
        P = np.asarray(P, dtype=float)
        if self.desempate == "frecuencia":
            secundaria = -self.prior_
        else:
            secundaria = np.arange(P.shape[1], dtype=float)
        secundaria = np.broadcast_to(secundaria, P.shape)
        return np.lexsort((secundaria, -np.round(P, 12)), axis=1)

    def predecir(self, X, top=3):
        """Las `top` posiciones más probables de cada jugador, con su probabilidad.
        Las posiciones con probabilidad 0 se devuelven como valor faltante (NaN)."""
        P = self.predict_proba(X)
        valores = P.to_numpy()
        orden = self.ranking(valores)[:, :top]
        filas = {}
        for j in range(top):
            idx = orden[:, j]
            prob = valores[np.arange(len(valores)), idx]
            filas[f"posicion_{j + 1}"] = [CLASES[i] if p > 0 else None for i, p in zip(idx, prob)]
            filas[f"prob_{j + 1}"] = prob
        return pd.DataFrame(filas, index=P.index)

    # -------------------------------------------------------------- persistencia
    def guardar(self, ruta):
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self, "metadatos_"):
            self.metadatos_["alpha"] = self.alpha
        joblib.dump(self, ruta, compress=3)
        return ruta

    @classmethod
    def cargar(cls, ruta):
        obj = joblib.load(ruta)
        if not isinstance(obj, cls):
            raise TypeError(f"{ruta} no contiene un {cls.__name__}")
        actuales = {"sklearn": sklearn.__version__, "numpy": np.__version__}
        guardadas = obj.metadatos_.get("versiones", {})
        difieren = {k: (guardadas.get(k), v) for k, v in actuales.items() if guardadas.get(k) != v}
        if difieren:
            warnings.warn(f"El modelo se guardó con otras versiones (guardada, actual): {difieren}")
        return obj
