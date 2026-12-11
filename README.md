# Clasificador de Posiciones de Fútbol

Proyecto de Machine Learning que, dadas las métricas de un jugador de fútbol, determina cuál es su posición más apta en el campo. La salida es una **distribución de probabilidad sobre posiciones**, no una única etiqueta.

> **Estado: versión 1.0.** Datos, modelo, evaluación, verificación de reproducibilidad, suavizado de probabilidades y un predictor listo para usar (`predecir`). El proyecto se cierra **sin validación con datos reales**: se entrenó y evaluó solo con calificaciones de un videojuego (ver [Limitaciones](#limitaciones)). La validación con datos reales queda documentada como trabajo futuro en [`docs/fase3_datos_reales.md`](docs/fase3_datos_reales.md).

## Arquitectura

El problema se aborda como una **cascada** con enrutamiento suave:

0. **Etapa 0: portero vs. jugador de campo.** Un árbol de decisión de profundidad 1 sobre las métricas `goalkeeping_*`. Los porteros terminan aquí.
1. **Nivel 1: bloque de campo** (`Defensa`, `Medio`, `Delantero`). Proyección con **Análisis Discriminante de Fisher** y clasificación con **KNN**.
2. **Nivel 2: posición específica**, con un submodelo por bloque. Cada uno usa **SFS** (selección secuencial de métricas) y **KNN**.

Las **9 clases finales** son: Central, Lateral, Carrilero, Pivote, Interior, Mediapunta, Mediocampista de banda, Extremo y Delantero centro. Los pares izquierda/derecha están fusionados (las métricas no contienen el lado del campo) y CF se funde con ST. Junto con `Portero`, el predictor maneja 10 clases.

```
Jugador → Etapa 0: ¿portero o campo?
            ├─ Portero → fin
            └─ Campo → Nivel 1 → P(bloque)
                       Nivel 2 → P(clase | bloque)   (un submodelo por bloque)

P(clase) = Σ_bloque  P(bloque) · P(clase | bloque)
```

Con el **enrutamiento suave**, el jugador pasa por todos los bloques ponderado por su probabilidad, de modo que un error del Nivel 1 deja de ser definitivo. El enrutamiento duro (solo el bloque más probable) se conserva para comparar.

Las probabilidades de KNN son proporciones de votos, así que una clase sin vecinos recibe probabilidad exactamente 0. El **suavizado aditivo** (parámetro `alpha`, pseudo-votos de Laplace en los dos niveles) evita esos ceros: `p' = (votos + alpha) / (k + alpha · C)`. Se recomienda `alpha = 0.1` (ver Resultados).

La taxonomía es un parámetro: `Cascada` recibe qué clase pertenece a qué bloque (`src/taxonomia.py`). Se evaluaron dos agrupaciones: **A** (Defensa / Medio / Delantero), que es la configuración por defecto, y **B** (con un bloque adicional `Banda`), que se descartó por ser más frágil.

Fisher, KNN, SFS y la cascada están implementados desde cero con NumPy/SciPy (`src/models/`) y validados contra scikit-learn.

## Datos

Para validar la arquitectura se usa el dataset de **EA Sports FC 24** (Kaggle):

- [`stefanoleone992/ea-sports-fc-24-complete-player-dataset`](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset)

El archivo original contiene varias versiones del juego, por lo que un mismo jugador aparece repetido (unas 180,000 filas). El preprocesamiento conserva un único registro por jugador, lo que deja **18,350 jugadores** y **43 métricas** de entrada (atributos en escala de 0 a 100, más estatura y peso).

Las etiquetas de EA FC son calificaciones de un videojuego, no comportamiento real en el campo. Esto limita lo que se puede distinguir (ver Resultados y Limitaciones). Los datos no se incluyen en el repositorio (ver [Datos y licencias](#datos-y-licencias)).

## Resultados hasta ahora

Evaluados sobre un conjunto de prueba de 3,670 jugadores (3,261 de campo), con la misma partición estratificada en todos los notebooks. Los resultados son reproducibles entre ejecuciones (ver Reproducibilidad); las diferencias de 1 a 2 puntos entre modelos están en el orden del error de muestreo (error estándar del top-1 ≈ 0.8 puntos).

| Componente | Resultado |
|---|---|
| Etapa 0 (portero vs. campo) | 100% de exactitud (409 porteros, sin errores) |
| Nivel 1 aislado (3 bloques de campo) | Exactitud ≈ 0.86 (clase mayoritaria: 0.41). Fisher comprime 37 métricas en 2 dimensiones y empata con KNN sin proyección |
| Cascada completa, 9 clases (enrutamiento suave, taxonomía A) | top-1 ≈ 0.68, top-2 ≈ 0.86, top-3 ≈ 0.935 sin suavizar y ≈ 0.944 con suavizado (un acierto exige probabilidad > 0 para la clase real); acierto ≈ 0.82 si se aceptan las posiciones secundarias del jugador |
| Predictor completo (10 clases, con porteros) | top-1 ≈ 0.72; los porteros se identifican sin errores |
| Enrutamiento suave vs. duro | El log-loss baja ≈ 39% (1.46 → 0.89) y mejoran top-2 y top-3; el top-1 no cambia |
| Cascada vs. modelos planos | No supera a los planos en top-1 (Fisher + KNN: 0.70; Random Forest: 0.73), aunque sí al KNN plano en log-loss (0.89 vs 0.98). Su valor es la interpretabilidad: cada bloque usa sus propias métricas |
| Taxonomía A vs. B (con bloque `Banda`) | A es igual o mejor (con 9 clases: mejor top-2, top-3 y log-loss; con 7 clases empatan). La selección de métricas de B cambia entre ejecuciones con desempeño equivalente y su calibración es peor. Se usa A |
| Clases fusionadas (7) | top-1 ≈ 0.76 (Random Forest: 0.79). Los jugadores de banda y los carrileros se ubican bien en su familia de rol |
| Calibración | La cascada A queda casi sobre la diagonal, con una ligera sobreconfianza en probabilidades altas. El Random Forest está subconfiado |
| AUC uno-contra-resto | Entre 0.89 y 0.99 por clase (el más bajo, Carrilero: 0.81) |
| Probabilidades nulas (sin suavizar) | En 82 de 3,261 jugadores de campo (2.5%) la clase real recibe probabilidad 0; el 44% de esos casos son Carrilero o Extremo, y el 82% los origina el Nivel 2 |
| Suavizado aditivo (`alpha = 0.1`) | Elimina los ceros (jugadores con la clase real por debajo de 0.001: 82 → 2). Log-loss 1.06 → 0.855 con recorte 1e-6 (−19%) y 0.8905 → 0.8555 con recorte 1e-3 (−4%); ECE 0.0049 → 0.0036. El top-1 no cambia y solo cambia la primera predicción de 23 jugadores (0.7%). No mejora Carrilero ni Extremo |
| Posiciones espejo (LB/RB, LW/RW...) | No se distinguen con estas métricas; se fusionan |

**Hallazgos principales**

- Hay dos tipos de error. Los **errores de prior**, como Mediapunta o Pivote frente a Interior: el modelo ordena bien (AUC ≈ 0.90) pero pierde el desempate por tamaño de clase, y el top-2 lo rescata. Y los **errores de información**, como Extremo vs. Mediocampista de banda (AUC 0.65) y Carrilero vs. Lateral (AUC 0.59): los atributos del videojuego casi no los distinguen.
- Por eso el top-1 subestima al modelo en las clases pequeñas, y conviene evaluar con top-2, top-3, AUC y log-loss.
- Combinar probabilidades entre niveles (enrutamiento suave) es lo que más mejora la calidad de las probabilidades.
- El suavizado evita las penalizaciones extremas por los ceros y mejora la calibración, pero no resuelve los errores de información: la probabilidad que recibe la clase real de Carrilero o Extremo casi no cambia.

## Limitaciones

Lo que este proyecto **demuestra** es que la arquitectura funciona como método sobre un sustituto de los datos reales: probabilidades bien calibradas, un enrutamiento suave que mejora la calidad de las probabilidades y resultados reproducibles. Lo que **no demuestra**:

- **No se validó con datos reales.** Las métricas de entrada son calificaciones de un videojuego (escala de 0 a 100), no estadísticas de rendimiento. El modelo solo es válido para esa escala y no debe usarse como herramienta de ojeo ni de decisión real.
- **No se sabe si las métricas de comportamiento real separan los roles que EA FC no separa** (Carrilero vs. Lateral, Extremo vs. Mediocampista de banda). Es una hipótesis abierta, no una conclusión.
- **Una sola partición de entrenamiento y prueba**, sin intervalos de confianza (no se calcularon). Las diferencias de 1 a 2 puntos entre modelos no son concluyentes, y las cifras por clase pequeña son especialmente imprecisas.
- **La selección de métricas por SFS no es única** cuando hay candidatas casi empatadas (se observó en la taxonomía B): no debe sobreinterpretarse qué métricas "definen" cada rol.
- **La taxonomía depende de las etiquetas de EA FC**, que son en parte convencionales; muchos jugadores reales ocupan varias posiciones.
- **El predictor requiere las 43 métricas** del dataset, en escala de 0 a 100.

## Uso del predictor

El notebook `05_predictor.ipynb` entrena el predictor, lo evalúa y lo guarda en `modelos/predictor_A.joblib` (sin suavizar). El notebook `06_suavizado.ipynb` genera, a partir de ese mismo modelo y sin reentrenar, la versión recomendada con `alpha = 0.1`: `modelos/predictor_A_suavizado.joblib`. Después se puede usar sin reentrenar:

```python
import sys
sys.path.append("ruta/al/repositorio")
from src.models.predictor import PredictorPosiciones

predictor = PredictorPosiciones.cargar("modelos/predictor_A_suavizado.joblib")
predictor.predecir(metricas_del_jugador, top=3)
```

`metricas_del_jugador` puede ser un diccionario `{métrica: valor}`, una `Series` o un `DataFrame` con varios jugadores. El resultado indica, para cada jugador, sus posiciones más probables con su probabilidad. Limitaciones:

- Requiere las 43 métricas del dataset, en escala de 0 a 100 (la estatura y el peso en cm y kg); rechaza entradas incompletas o con valores nulos y avisa si hay valores fuera de escala.
- Se entrenó con calificaciones de EA FC y no es válido para estadísticas reales por 90 minutos.
- El archivo guardado usa `joblib` (`pickle`): carga únicamente archivos de confianza. Los modelos no se versionan (`modelos/` está en `.gitignore`).
- El suavizado es un parámetro del predictor (`predictor.alpha`) que se puede cambiar sin reentrenar. Los modelos guardados antes de añadirlo se cargan sin suavizar y dan exactamente las mismas predicciones que antes.

## Reproducibilidad

Los resultados son deterministas: ejecuciones separadas dan probabilidades idénticas, también con distinto número de hilos de MKL. Tres decisiones lo garantizan:

- El KNN redondea las distancias y resuelve los empates por índice (`desempate`, activado por defecto). Con métricas enteras hay muchos empates de distancia, y sin este desempate el resultado sería frágil ante ruido numérico.
- La evaluación usa un orden estable (`np.argsort(..., kind="stable")`) para elegir la clase más probable. Con el orden por defecto de NumPy, un empate exacto entre dos clases se resolvía distinto según la función usada y producía discrepancias de hasta 1.4 puntos en el acierto de una posición.
- El predictor ordena las clases empatadas por su frecuencia en el entrenamiento (`desempate="frecuencia"`). El criterio no afecta al desempeño (afecta a 19 de 3,261 jugadores y es neutro en las métricas), pero deja la decisión explícita.

Para verificarlo en otra máquina:

```bash
python scripts/verificar_reproducibilidad.py sensibilidad
python scripts/verificar_reproducibilidad.py correr resultados/run1
python scripts/verificar_reproducibilidad.py correr resultados/run2
python scripts/verificar_reproducibilidad.py comparar resultados/run1 resultados/run2
```

## Estructura del proyecto

```
clasificador-posiciones-futbol/
├── data/
│   ├── raw/          # Datos crudos descargados (no versionados)
│   └── processed/    # jugadores_procesados.csv y posiciones_jugadores.csv (no versionados)
├── notebooks/
│   ├── 01_exploracion.ipynb      # Análisis exploratorio
│   ├── 02_nivel1_fisher.ipynb    # Etapa 0 y Nivel 1
│   ├── 03_taxonomia.ipynb        # Taxonomías de clases, probabilidades y posiciones secundarias
│   ├── 04_nivel2_cascada.ipynb   # Nivel 2, cascada con enrutamiento suave y evaluación completa
│   ├── 05_predictor.ipynb        # Predictor empaquetado: predecir, desempate y guardado
│   └── 06_suavizado.ipynb        # Suavizado de las probabilidades y modelo recomendado
├── scripts/
│   ├── verificar_reproducibilidad.py   # Comparación de resultados entre ejecuciones
├── src/
│   ├── taxonomia.py              # Posiciones -> clases finales -> bloques
│   ├── data/
│   │   └── make_dataset.py       # Descarga, limpieza y mapeo de posiciones
│   └── models/
│       ├── fisher.py             # Análisis Discriminante de Fisher
│       ├── knn.py                # KNN vectorizado con desempate determinista
│       ├── nivel1.py             # Escalado + Fisher + KNN (Nivel 1)
│       ├── sfs.py                # Selección secuencial de métricas + KNN (Nivel 2)
│       ├── cascada.py            # Cascada con enrutamiento suave y suavizado aditivo
│       ├── predictor.py          # Etapa 0 + cascada: predecir, guardar y cargar
│       └── metricas.py           # Utilidades de evaluación
├── modelos/                      # Modelos entrenados (no versionados)
├── resultados/                   # Salidas de la verificación (no versionadas)
├── environment.yml
├── LICENSE
└── README.md
```

## Requisitos

- [Anaconda](https://www.anaconda.com/) o Miniconda
- Cuenta de Kaggle con un token de API

Librerías principales: `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyterlab` y `kaggle`.

## Configuración

### 1. Crear el entorno

Desde la raíz del repositorio:

```bash
conda env create -f environment.yml
conda activate futbol
```

### 2. Credenciales de Kaggle

Crea un token desde *Settings → API → Create New Token* en Kaggle. Según la versión de la plataforma, recibirás uno de estos dos formatos.

**Archivo `kaggle.json`** (formato clásico). Muévelo a la carpeta de tu usuario.

En Windows (PowerShell):

```powershell
mkdir "$env:USERPROFILE\.kaggle" -ErrorAction SilentlyContinue
Move-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

En Linux/macOS:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

**Token de texto que empieza con `KGAT_`** (formato nuevo). Guárdalo en un archivo `access_token` en la misma carpeta, o en la variable de entorno `KAGGLE_API_TOKEN`.

En Windows (PowerShell):

```powershell
mkdir "$env:USERPROFILE\.kaggle" -ErrorAction SilentlyContinue
Set-Content -Path "$env:USERPROFILE\.kaggle\access_token" -Value "KGAT_pega_tu_token_aqui" -NoNewline
```

En Linux/macOS:

```bash
mkdir -p ~/.kaggle
echo -n "KGAT_pega_tu_token_aqui" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

Para comprobar que la autenticación funciona:

```bash
kaggle datasets list -s "ea sports fc 24"
```

> Los tokens son credenciales privadas y nunca deben subirse al repositorio.

### 3. Obtener y procesar los datos

```bash
python src/data/make_dataset.py
```

Descarga el dataset a `data/raw/` (se omite si ya existe) y genera en `data/processed/` los archivos `jugadores_procesados.csv` (métricas y etiquetas) y `posiciones_jugadores.csv` (lista completa de posiciones de cada jugador).

### 4. Cómo abrir los notebooks

```bash
conda activate futbol
jupyter lab
```

Ejecútalo desde la raíz del repositorio y abre los notebooks de la carpeta `notebooks/` en orden. Los notebooks 04, 05 y 06 tardan varios minutos por la selección de métricas con validación cruzada. El notebook 05 guarda el modelo en `modelos/`, y el 06 reutiliza ese modelo para generar la versión suavizada.

## Hoja de ruta

- [x] Definir la arquitectura del ensamble
- [x] Inicializar el repositorio y su estructura
- [x] **Fase 1:** ingesta y preprocesamiento de datos
  - [x] Descarga automatizada con la API de Kaggle
  - [x] Aislar la posición principal de cada jugador
  - [x] Mapear las posiciones específicas a las categorías generales
  - [x] Exportar las matrices `X` e `y`
- [x] **Fase 2:** modelado
  - [x] Etapa 0: árbol de decisión que separa porteros y jugadores de campo
  - [x] Nivel 1: Fisher + KNN para el bloque de campo
  - [x] Comparación de taxonomías de clases (se adopta la taxonomía A)
  - [x] Evaluación de las probabilidades de KNN (calibración, log-loss, top-k, AUC)
  - [x] Nivel 2: SFS + KNN por bloque, con enrutamiento suave
  - [x] Evaluación del ensamble completo frente a modelos planos
  - [x] Verificación de reproducibilidad entre ejecuciones
  - [x] Función `predecir`, criterio de desempate explícito y guardado del modelo
  - [x] Suavizado aditivo de las probabilidades del KNN (`alpha = 0.1`)
- [x] **Fase 3.0:** estudio de fuentes de datos reales
- [ ] **Fase 3:** validación con datos reales — *no realizada; trabajo futuro*

## Trabajo futuro: validación con datos reales

La pregunta abierta es si las métricas de comportamiento real separan los roles que EA FC no separa. FBref retiró sus estadísticas avanzadas en enero de 2026, así que la fuente candidata es **StatsBomb Open Data**, cuyas alineaciones indican la posición de cada jugador y se mapean sin pérdida a las clases del modelo. Esto se dejó como trabajo futuro debido a las limitaciones para usar los datos (licencias).

Otras mejoras posibles: intervalos de confianza por *bootstrap* de las métricas y recalibración del Random Forest como referencia más justa.

## Datos y licencias

- **EA Sports FC 24 (Kaggle).** Es el único dato con el que se entrenó y evaluó. Según la ficha del dataset (consultada en una copia, no en la propia página de Kaggle), los datos se extrajeron de sofifa.com y se declaran con licencia CC0. Esa licencia la declara quien subió el dataset y no resuelve por sí sola los derechos de EA o de SoFIFA sobre el contenido del juego; por eso **los datos no se incluyen en este repositorio**: cada persona los descarga de Kaggle con `make_dataset.py`.

## Licencia

El código se distribuye bajo licencia MIT (ver [`LICENSE`](LICENSE)). Los datos tienen sus propias condiciones, descritas arriba.