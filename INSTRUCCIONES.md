# Análisis de espectrogramas — Instrucciones

## ¿Qué hace el programa?

Sirve para estudiar las vocalizaciones ultrasónicas (USV) de las ratas del experimento:

1. **Cargás** el video de la sesión y uno o dos audios (`.wav`, micrófonos Cancha y Tribuna).
2. **Ves** el espectrograma y lo ajustás (colores, rango de frecuencias, contraste…).
3. **Detectás** vocalizaciones automáticamente. El detector principal además las clasifica en **Flat**, **FM** o **harmonic**.
4. **Reproducís** video y espectrograma sincronizados en ventanas aparte, y marcás a mano lo que te interese (cada marca guarda una captura).
5. **Comparás** el detector contra la planilla de anotaciones manuales de la cátedra, para medir cuánto encuentra, cuánto clasifica bien y cuántos falsos positivos da.

---

## Requisitos

- Windows 10 / 11 de 64 bits.
- Python **3.11 o 3.12** (64 bits). Al instalarlo desde https://python.org/downloads/ marcá **"Add Python to PATH"**.

## Instalación (una sola vez)

En **PowerShell**, dentro de la carpeta del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Si `Activate.ps1` da error de permisos:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> y volvé a activar el entorno.

Verificación:

```powershell
python -c "import PyQt5, cv2, librosa, pandas, openpyxl; print('Todo OK')"
```

## Cómo correr el programa

```powershell
.venv\Scripts\Activate.ps1
python main.py
```

Cada vez que se sube algo a `main`, GitHub arma también un `.exe` (ver *Releases* del repositorio) que se puede usar sin instalar Python.

### Dos modos: `--todo` y `--limpio`

Lo que el detector encuentra en las franjas de ruido de fondo (40-44 y 64-66 kHz) sale como **dudosa**, para revisar a mano. Hay dos maneras de abrir el programa, según qué se quiera ver:

```powershell
python main.py            # modo TODO (el de siempre): todas las dudosas de la zona de ruido
python main.py --limpio   # modo LIMPIO: descarta las de menos de 24 dB en esa zona
```

Con el `.exe` es igual: `AnalisisEspectrograma.exe --limpio`. El modo activo se ve en el título de la ventana y no se guarda: la próxima vez que se abre sin `--limpio`, vuelve al modo TODO. Detalle y números en `core/modo.py`.

---

## Uso paso a paso

### Paso 1 — Cargar archivos

- **Cargar Video…**: el `.avi` / `.mp4` de la sesión. Es opcional si solo querés mirar el audio.
- **Cargar Audio 1 (.wav)…**: el audio principal (normalmente `ch1_(Cancha)…wav`).
- **Cargar Audio 2 (.wav)…**: opcional, por ejemplo el de Tribuna, para verlos lado a lado.

### Paso 2 — Configurar el espectrograma

La caja se puede plegar. Los ajustes principales:

| Control | Para qué sirve |
|---|---|
| **Colormap** | Paleta de colores. En gris las llamadas débiles cerca de 40 kHz se ven poco; con una paleta de color se distinguen mejor. |
| **Invertir colores** | Invierte la paleta (por ejemplo, negro sobre blanco). |
| **Min dB / Max dB** | Cuánto ruido de fondo se esconde y dónde se satura el color. |
| **Modo umbral (binario)** | Muestra solo lo que pasa el **Umbral**, en blanco y negro. |
| **Freq. mín / máx (Hz)** | Rango visible. Para USV de rata, algo como 20 000 – 110 000 Hz. |
| **Ventana FFT** | Más grande = más detalle en frecuencia, menos en tiempo. |
| **Hop length** | Más chico = más detalle en tiempo (y más lento). |
| **Contraste / Brillo** | Realzan la imagen. |
| **Normaliz. por banda** | Saca el ruido de fondo constante de cada franja de frecuencia. |
| **Duración (s)** | Cuántos segundos abarca la vista en las ventanas del Paso 3. |

Botones:

- **Ver espectrograma**: lo calcula y lo muestra a la derecha con los ajustes actuales.
- **Detectar vocalizaciones** ← *el detector principal*. Busca en todo el audio y clasifica cada llamada en Flat (verde), FM (naranja) o harmonic (violeta). Resultado: `registros/<video>tipos.csv`.
- **Detectar USVs**: detector simple por coincidencia de dos bandas (flechas rojas). Resultado: `registros/<video>auto.csv`.
- **Detección fuertes**: solo los trazos bien marcados, descartando golpes (flechas ámbar). Resultado: `registros/<video>fuertes.csv`.

### Paso 3 — Ver en ventanas

- **Offset audio (s)**: si audio y video no empiezan juntos. Positivo = el audio empieza después.
- **Abrir Ventanas**: abre el video y el/los espectrograma(s) sincronizados, con las detecciones dibujadas.

Atajos en las ventanas de reproducción:

| Tecla | Acción |
|---|---|
| `Espacio` | Reproducir / pausar |
| `←` / `→` | Un frame atrás / adelante |
| `Shift + ←/→` | 10 frames |
| `Ctrl + ←/→` | Paso fino en milisegundos |
| `Inicio` / `Fin` | Ir al principio / al final |
| `+` / `-` | Zoom de tiempo en el espectrograma |
| `0` | Restablecer la vista |

**Marcar a mano:** el botón **📸 Capturar** guarda una imagen combinada (video + espectrogramas) en `capturas/` y anota el instante en `registros/<video>.csv`.
En **Tipos de captura manual** (ventana principal) podés crear tipos propios, por ejemplo "dudosa" o "golpe". Cada tipo tiene su botón y su color en las ventanas.

### Paso 4 — Comparar contra la planilla

Mide el detector contra lo anotado a mano por la cátedra.

1. **Elegir planillas y carpeta de audios…**: se eligen tres cosas, que quedan guardadas para la próxima vez:
   - la planilla de vocalizaciones (`registro muestreo.xlsx`, hoja *Registro*, la de la columna `Call_type`);
   - la planilla del experimento (`RegistroExperimental.Xmaze.xlsx`, la que dice qué audio corresponde a cada rata y ensayo);
   - la carpeta de audios, organizada así: `audios/2026-02-09/Ensayo1/ch1_(Cancha)T0000001.wav`.
2. **Umbrales del detector**: el panel muestra los parámetros principales con su valor calibrado entre paréntesis. Se pueden mover para probar sin tocar código.
3. **Comparar contra la planilla**: corre el detector sobre todos los audios que puede cruzar con la planilla. Tarda varios minutos y se puede cancelar.

La ventana de resultados muestra:

- cuántas encontró, cuántas clasificó bien y cuántos falsos positivos dio;
- la **matriz de confusión** por tipo (filas: planilla, columnas: detector);
- la lista de errores, que se puede filtrar por *No encontradas*, *Tipo equivocado* y *Falsos positivos*.

**Exportar CSV** guarda el detalle en `registros/comparacion_<fecha>.csv`, con la fila del Excel de cada caso.

> **Ojo con los umbrales guardados:** lo que movés en el panel se guarda en `config/validacion.json` y **pisa** los valores calibrados del código. Si actualizás el código y cambió un valor calibrado, vas a seguir usando el viejo hasta que lo vuelvas a poner en el panel.

> **Una llamada se considera "la misma"** si la detección empieza a menos de 0,30 s del instante anotado.

---

## Dónde queda cada cosa

| Carpeta / archivo | Qué hay |
|---|---|
| `main.py` | Punto de entrada del programa. |
| `core/` | La lógica: espectrograma, detectores, clasificador, lectura de planillas y comparación. |
| `core/parametros.py` | **Todos los umbrales del detector**, cada uno con la medición que justifica su valor. Es el primer lugar donde mirar para entender por qué el detector hace lo que hace. |
| `core/tipo_detector.py` | El detector principal (el de *Detectar vocalizaciones*). |
| `core/planilla.py` | Lectura de las planillas Excel. `ANOTACIONES_EXTRA` lista las llamadas reales que faltan en la planilla y que ya se verificaron a mano. |
| `core/comparador.py` | La comparación del Paso 4. |
| `ui/` | La interfaz (ventana principal, ventanas de reproducción, ventana de resultados). |
| `workers/` | Tareas que corren en segundo plano para que la interfaz no se trabe. |
| `analisis/` | Scripts de calibración que se corren desde la terminal (ver abajo). |
| `config/` | Configuración guardada: tipos de captura y rutas y umbrales del Paso 4. |
| `docs/` | Presentaciones, consultas a la cátedra y material de apoyo. |
| `registros/` | CSV que genera el programa (detecciones, marcas, comparaciones) y `revision_detecciones.xlsx`, las marcas de revisión a mano de la ventana de comparación. No se sube a git. |
| `extracciones/` | Las vocalizaciones en WAV que saca `analisis.extraer_vocalizaciones` (ver *Scripts de análisis*). Los WAV no se suben a git. |
| `capturas/` | Imágenes de las marcas manuales. No se sube a git. |
| `mandarANotebook/` | Copia de planillas y audios para usar el Paso 4 en otra PC. No se sube a git. |

Las planillas y los audios **no están en el repositorio** (pesan varios GB). En otra PC hay que copiarlos aparte y elegirlos en el Paso 4.

## Scripts de análisis

Se corren con el entorno activado, desde la carpeta del proyecto:

| Comando | Qué hace |
|---|---|
| `python -m analisis.construir_dataset` | Mide las vocalizaciones anotadas y arma `analisis/dataset.csv`. |
| `python -m analisis.evaluar` | Mide el clasificador sobre ese dataset (separando sesiones de calibración y de prueba). |
| `python -m analisis.calibrar` | Busca los cortes del clasificador sobre las sesiones de calibración. |
| `python -m analisis.preparar_notebook` | Muestra qué copiaría a `mandarANotebook/` para llevar el Paso 4 a otra PC; con `--copiar` lo copia. |
| `python -m analisis.extraer_vocalizaciones` | Saca en WAV, sin ruido, las vocalizaciones que el detector clasifica bien, para reproducirlas con un parlante ultrasónico. Ver abajo. |

Estos scripts buscan las planillas en una carpeta `excel/` y los audios en `audios/`, las dos en la raíz del proyecto. Si en tu PC los datos están en otro lado (por ejemplo en `mandarANotebook/`), dan error de "no se encuentra la ruta".

Para medir el detector completo, usá el **Paso 4** del programa, que es lo más actualizado.

### Extraer vocalizaciones limpias en WAV (para el parlante ultrasónico)

Toma las vocalizaciones que el detector encuentra **y** clasifica igual que la planilla, y guarda cada una en su propio WAV, sin el ruido de la grabación. Tarda poco más de un minuto, porque primero corre la comparación contra la planilla para saber cuáles están bien.

```powershell
python -m analisis.extraer_vocalizaciones                          # las Flat Gol (por defecto)
python -m analisis.extraer_vocalizaciones --tipo Flat
python -m analisis.extraer_vocalizaciones --tipo FM
python -m analisis.extraer_vocalizaciones --tipo harmonic --max 20 # sólo las 20 más largas
python -m analisis.extraer_vocalizaciones --tipo Flat --min-ms 20  # sólo las que duran más de 20 ms
python -m analisis.extraer_vocalizaciones --tipo todas
```

Deja todo en `extracciones/<tipo>/` (cada vez que se corre, esa carpeta se borra y se vuelve a armar):

| Qué | Para qué |
|---|---|
| `limpia/` | **El sonido real de la rata, sin nada más.** Se conserva sólo una franja angosta que sigue la línea de la llamada (y su armónico, si tiene); se borra el ruido grave, el moteado de ~97 kHz y lo que hay antes y después. |
| `sintetica/` | **La llamada generada de cero**, con la misma frecuencia y el mismo volumen a lo largo del tiempo que la original. Ruido cero: no trae nada de la grabación. Es lo que se suele usar para reproducir con parlante. |
| `original/` | El recorte tal cual, con ruido, para comparar. |
| `para_escuchar/` | Las tres versiones **10 veces más lentas**: bajan de ~45 kHz a ~4.5 kHz y se escuchan con auriculares. Sirven para elegir cuáles usar, **no** para el parlante. |
| `todas_juntas_*.wav` | Todas las del tipo una atrás de otra, separadas por 0.3 s de silencio. |
| `indice.csv` | De qué sesión, momento y fila del Excel sale cada archivo; duración según el detector y duración de la versión limpia. |
| `comparacion.png` | Espectrograma de original / limpia / sintética de cada una (hasta 8). **Miralo antes de usarlas.** |

Para tener en cuenta:

- **Los WAV para el parlante son los de `limpia/` y `sintetica/`**, a 250 kHz, 16 bits, todos al mismo pico (−1 dBFS).
- **Hace falta una placa o un reproductor que maneje 250 kHz.** Una placa de sonido común (44.1 / 48 kHz) no puede reproducir 45 kHz. Si el equipo llega sólo a 192 kHz, hay que convertir los archivos a 192 kHz (las fundamentales, de 35 a 52 kHz, entran igual).
- **El volumen real (dB SPL)** depende del parlante y del amplificador: si importa, se calibra con un micrófono de medición.
- **Las llamadas muy débiles pueden salir recortadas**: el script avisa cuando la versión limpia quedó bastante más corta que lo que midió el detector (en `indice.csv` están las dos duraciones). Esas conviene no usarlas. De las 7 Flat Gol, la de la fila 254 (21 dB) es la única así.
- **Promediar varias llamadas no sirve**: cada una tiene la frecuencia un poco distinta y las ondas no arrancan sincronizadas, así que al sumarlas se cancelan.
- Las harmonic incluyen el armónico, pero esas no se revisaron a ojo todavía: mirá el `comparacion.png` antes de usarlas.
- Los WAV no se suben a git (`*.wav` está en `.gitignore`).

---

## Problemas comunes

| Síntoma | Solución |
|---|---|
| `ModuleNotFoundError: No module named …` | El entorno no está activado (`.venv\Scripts\Activate.ps1`) o falta instalar: `pip install -r requirements.txt`. |
| El espectrograma tarda mucho | Subí **Hop length** o bajá **Ventana FFT**, o achicá **Duración (s)**. |
| El preview queda en gris | Se está calculando en segundo plano; esperá. |
| Video y espectrograma desincronizados | Ajustá **Offset audio** en el Paso 3. |
| El Paso 4 dice "Falta elegir…" | Volvé a elegir planillas y carpeta de audios; puede que se hayan movido. |
| El Paso 4 dice que hay sesiones sin audio | Falta el `.wav` en la carpeta del día y ensayo correspondiente. El nombre exacto sale de la planilla Xmaze. |
| Los números del Paso 4 no coinciden con los de otra persona | Revisá los umbrales del panel: los guardados pisan a los calibrados (ver el aviso del Paso 4). |
