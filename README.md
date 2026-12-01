# Pronóstico multihorizonte de BTC/USDT con MLP y MLOps

**Proyecto integrador — Deep Learning, sección 2.21.**

El objetivo es predecir los próximos 7, 14, 21 o 28 cierres diarios de Bitcoin (USDT), utilizando exclusivamente sus últimos L cierres. También se modela una serie univariada alternativa de volatilidad realizada de 30 días (anualizada). No se añaden variables exógenas.

## Estado de la entrega

- Código, cuatro notebooks, pruebas, API, Dockerfile y CI incluidos.
- El entorno de elaboración no tiene salida de red para descargar los archivos ZIP de Binance ni instalar TensorFlow/tsxv. No se incluyen resultados empíricos reales, ni modelos de producción, ni `data/dataset.csv` real. El comando de descarga genera ese archivo con su manifiesto. El directorio `demo/`, si está incluido, contiene únicamente resultados sintéticos de una prueba técnica en Keras/PyTorch, con un espacio de búsqueda y folds reducidos. No representa desempeño de BTC real.
- Los notebooks son ejecutables y documentados, no se presentan como notebooks ejecutados con datos de mercado. El comando principal genera todas las salidas reales tras instalar dependencias y descargar datos.
- La API productiva retorna 503 hasta que estén los modelos y scalers. No se desplegó un contenedor remoto. La CI queda configurada, no ejecutada en GitHub.

## 1. Instalación (Python 3.10 recomendado)

En PowerShell, desde la carpeta del proyecto:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

En Linux/macOS (CPU): `python3.10 -m venv .venv && source .venv/bin/activate`. TensorFlow en macOS ARM puede requerir una variante compatible. Las versiones fijadas están orientadas a Linux x86_64/Windows CPU. Para GPU en Windows se recomienda WSL2. No se necesita clave de Binance. 

## 2. Descargar y validar

```bash
python -m src.data
```

Se descargan velas diarias spot BTCUSDT de enero de 2018 a diciembre de 2025 (2.922 días esperados). El archivo es `data/dataset.csv` (`Date,Close`, UTC), y `data/dataset.source.json` incluye fuente, fechas, número de filas y SHA-256. Se valida continuidad, valores positivos, duplicados y rango. Los archivos diarios equivalen al cierre de la última vela de un minuto del día UTC: se usa directamente la resolución de un día para que los horizontes sean días y no minutos. Desde 2025 Binance usa microsegundos para spot; se normaliza el timestamp. No se interpolan días faltantes.

## 3. Ejecutar los experimentos

```bash
python -m src.pipeline --target both
```

Equivale a correr, en orden, los cuatro notebooks con JupyterLab (`jupyter lab`), seleccionando el kernel del entorno virtual. Alternativamente:

```bash
python -m src.pipeline --stage eda
python -m src.pipeline --stage search --target both
python -m src.pipeline --stage train --target both
python -m src.pipeline --stage diagnostics --target both
```

Por defecto: 584 candidatos por objetivo, sobre L=14, H=14, y luego se reutiliza la topología ganadora para los 16 pares. Es una alternativa permitida por el enunciado: controla el costo y compara lags/horizontes con una topología constante, pero no demuestra un óptimo por par. Para búsqueda exhaustiva por cada combinación (9.344 candidatos por objetivo, más entrenamiento por folds):

```bash
python -m src.pipeline --target both --exhaustive
```

No mezclar outputs de ejecuciones diferentes; usar una carpeta limpia (`--root ruta`) o respaldar las anteriores. La búsqueda completa puede ser costosa en CPU. El entrenamiento usa 30 épocas máximas, early stopping con paciencia 5, Adam, MSE, batch de 32, sin shuffle, semilla reproducible. El backend puede tener pequeñas diferencias numéricas. La búsqueda usa el último fold causal disponible, no el hold-out. Para evitar mirar el test en cada candidato, `holdout_rmse` queda vacío durante la búsqueda: solo se reporta para modelos finales en `holdout_metrics.csv`. Es una decisión metodológica deliberada respecto al borrador del profesor. Si no hay candidatos con gap <15%, se escoge el menor RMSE y se documenta `balanced=False`.

## 4. Diseño estadístico

`r_t=ln(P_t/P_(t-1))`, `sigma_t=std(r_(t-29),...,r_t)*sqrt(365)`, desviación poblacional, 30 retornos. La volatilidad usa solo observaciones presentes/pasadas y se pronostica con sus propios lags; no entra como feature del modelo de precio. Se reserva el último max(10%, 56 días) antes de EDA/modelado; se usa la misma fecha de corte para ambas series. No hay ajuste sobre el hold-out. Los orígenes en test avanzan diariamente con lags reales conocidos al momento de cada pronóstico (backtest rolling-origin, no pronóstico recursivo desde el primer día).

Para cada L,H se construye X con los L valores previos y y con H observaciones futuras consecutivas. Los scalers X e y se ajustan solo con las ventanas de train; las métricas se calculan tras invertir la transformación. Las arquitecturas tienen 1–3 capas ocultas, 32/64/128/256 neuronas por capa, máscaras booleanas completas y dropout 0.5. Salida lineal de H neuronas. La elección prioriza gap relativo <15% y RMSE de validación; gap se mide en la misma época restaurada, escala original y modo inferencia (dropout apagado). Las curvas usan RMSE escalado.

### Particularidad de tsxv

Se usa `timeseries-cv==0.1.5` (import `tsxv`, no instalar otro paquete llamado tsxv). La implementación pública devuelve diccionarios de folds, y Forward Chaining/K-Fold pueden tener una sola ventana en validación. BDS no es calculable así. En `src/splits.py` se invoca cada función nativa con los índices temporales, L, H y un salto grueso adaptativo (aprox. N/12); las anclas de validación se expanden a bloques de orígenes diarios (salto efectivo 1), y se reconstruye train: prefijo pasado para Forward Chaining y complemento para las otras dos. Se purgan todos los targets train que se solapan con cualquier target de validación. Se conservan hasta 5 folds representativos por estrategia. El método conserva el papel de cada estrategia, pero **no reproduce literalmente los folds nativos**; es una adaptación para hacer BDS y evaluación multistep válidos. Group K-Fold puede tener tramos de validación separados; para BDS h=1 se usa el tramo contiguo más largo y se reporta `BDS_n`. No se mezclan aleatoriamente las ventanas. K-Fold y Group K-Fold pueden aprender del futuro y por eso se comparan, pero no se usan para escoger los modelos operativos. Forward Chaining es causal por construcción. Los errores entre estrategias no son una comparación perfectamente emparejada de las mismas fechas; interpretarlos con cautela. Los p-valores se promedian solo descriptivamente, no como prueba combinada.

Por fold y paso se calculan MAE, MSE, RMSE y MAPE; `step=0` es media aritmética sobre los H pasos (RMSE medio por paso, no raíz del MSE global). MAPE excluye denominadores cercanos a cero. Se aplica BDS (statsmodels, dimensión 2) al residuo real–predicho de h=1; p<=0.05 rechaza iid, p>0.05 no lo rechaza. Se reporta NaN si no es estimable. Se compara con persistencia (último valor repetido H veces). Para cada H se elige L por menor RMSE de Forward Chaining y se reentrena con todas las ventanas pre-hold-out durante la mediana de las mejores épocas de CV. No se elige usando test. El hold-out se calcula únicamente para los cuatro modelos ganadores de cada objetivo; las gráficas de otros lags solo muestran la serie real del hold-out, sin simular predicciones de modelos no seleccionados. La salida lineal puede producir valores fuera del dominio, especialmente para volatilidad; no se recortan predicciones para no alterar evaluación. Es una limitación del modelo.

## 5. API y despliegue

Una vez entrenados los modelos reales:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Documentación: http://localhost:8000/docs. `GET /health` comprueba los cuatro modelos de cierre; `GET /models` devuelve la configuración, incluyendo cantidad de lags requerida y los últimos lags conocidos. `POST /predict` devuelve un vector de H valores. Enviar lags del más antiguo al más reciente; el modelo de volatilidad espera valores de volatilidad anualizada en fracción, no porcentajes. No se debe reutilizar el mismo tamaño de entrada para todos los horizontes sin revisar metadata.

Ejemplo PowerShell que consulta la configuración y utiliza sus últimos lags:

```powershell
$models = Invoke-RestMethod http://localhost:8000/models
$body = @{ horizon = 14; target = 'Close'; lags = $models.Close.'14'.last_lags } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body $body
```

Docker (entrenar primero):

```bash
docker build -t btc-mlops:1.0 .
docker run --rm -p 8000:8000 btc-mlops:1.0
```

El Dockerfile solo copia la API y los artefactos del modelo, no los resultados ni el dataset (innecesarios para inferencia). La CI instala dependencias, ejecuta linter/tests y construye imagen; publicar o desplegar a un servicio externo requiere credenciales y decisión del equipo. Al cambiar modelos reiniciar Uvicorn (caché en memoria). No cargar archivos joblib de fuentes no confiables.

## 6. Pruebas y modo de demostración

```bash
python -m pytest -q
python -m src.pipeline --smoke --target both
```

El modo smoke usa 420 observaciones simuladas con semilla 42, 5 arquitecturas, 2 épocas, folds de prueba propios y guarda exclusivamente en `demo/`. No evalúa la librería tsxv ni la exactitud de mercado. Para probar la API con esos artefactos, en PowerShell:

```powershell
$env:MODEL_DIR = "$PWD/demo/app"
uvicorn app.api:app --port 8000
```

## 7. Organización

```
time-series-mlops/
├── data/                 # descarga y manifiesto al ejecutar
├── notebooks/            # 1 EDA, 2 búsqueda, 3 entrenamiento, 4 residuos
│   └── figs/             # figuras generadas
├── src/                  # lógica reusable: data, splits, model, metrics, pipeline
├── app/                  # API, schemas, .keras, .joblib y metadata (al entrenar)
├── results/              # CSV por configuración, predicciones .csv.gz, discusión
├── tests/                # pruebas de modelos, API y causalidad
├── demo/                 # prueba sintética aislada (si incluida)
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .github/workflows/ci.yml
```

Resultados clave: `architecture_search_lag14_h14.csv`, `top5_lag14_h14.csv`, `best_architectures.csv`, `metrics_by_step_fold.csv`, `validation_summary.csv`, `lag_horizon_rmse.csv`, `selected_models.csv`, `holdout_metrics.csv`, `holdout_residual_diagnostics.csv`, `analysis.md`. Los resultados de volatilidad usan prefijo `volatility_`. Los archivos de predicción tienen fecha de origen y target, paso, real, MLP, naive y residuo. Para interpretar la búsqueda, consultar `architecture_effect_*` y `top3_*`. 

## 8. Fuentes

- Lihki Rubio, material Deep Learning, sección 2.21: https://lihkir.github.io/DeepLearning/ann_theory.html#id8
- Binance Public Data: https://github.com/binance/binance-public-data
- timeseries-cv 0.1.5: https://pypi.org/project/timeseries-cv/ y https://github.com/DidierRLopes/timeseries-cv
- BDS: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.bds.html
- Keras: https://keras.io/api/models/sequential/

### Evidencia local efectivamente obtenida

El smoke de ambos objetivos terminó: 48 combinaciones y 144 folds por objetivo, ocho artefactos Keras finales y sus scalers, 73 figuras. Pytest: 30 aprobadas y 3 omitidas (tsxv no instalado), con advertencias de compatibilidad NumPy/Keras en backend Torch. Se probaron las ocho combinaciones target/horizonte de la API con los modelos de demo exportados: todas respondieron 200 y devolvieron la longitud solicitada. Ver `demo/results/pytest.log`, `smoke.log`, `api_verification.json` y `analysis.md`. El entorno de prueba local fue Python 3.13, Keras 3.13.2 y Torch 2.10; no equivale a la validación del entorno productivo TensorFlow 2.16 / Python 3.10.
