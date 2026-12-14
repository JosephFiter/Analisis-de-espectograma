"""
Extrae en archivos WAV las vocalizaciones que el detector encuentra y
clasifica bien, sin el ruido de la grabación, para reproducirlas con un
parlante ultrasónico.

    python -m analisis.extraer_vocalizaciones                      # Flat Gol
    python -m analisis.extraer_vocalizaciones --tipo Flat
    python -m analisis.extraer_vocalizaciones --tipo harmonic --max 20
    python -m analisis.extraer_vocalizaciones --tipo Flat --min-ms 20
    python -m analisis.extraer_vocalizaciones --tipo todas

Tres versiones de cada llamada, en extracciones/<tipo>/
------------------------------------------------------
* original/   el recorte tal cual, con el ruido de la grabación. De referencia.
* limpia/     el sonido real de la rata y nada más. El detector sigue la
              línea de la llamada frame por frame (core/descriptores.py,
              Analizador.contorno); se conserva sólo una franja angosta
              alrededor de esa línea — y de su doble, si la llamada tiene
              armónico — y se borra todo lo demás: el ruido grave, el moteado
              de ~97 kHz y lo que hay antes y después.
* sintetica/  la llamada generada de cero: un tono que recorre la misma
              frecuencia que la original, con el mismo volumen a lo largo del
              tiempo (sacado de la versión limpia), más el armónico si lo
              tiene. No trae nada de la grabación, así que no tiene ruido.

Todas a 250 kHz, como las grabaciones: es lo que necesita un parlante
ultrasónico. Cada archivo va normalizado al mismo pico (-1 dBFS); el nivel
real en dB SPL depende del parlante y hay que calibrarlo ahí.

Además:
* para_escuchar/  las tres versiones LENTO veces más lentas (mismas muestras
  con otra frecuencia de muestreo en el encabezado, así que el tono baja en la
  misma proporción: 10x lleva ~48 kHz a ~4.8 kHz).
* todas_juntas_<version>.wav  todas las del tipo, separadas por un silencio.
* indice.csv       de qué sesión, momento y fila del Excel sale cada una.
* comparacion.png  espectrograma de las tres versiones, para ver la limpieza.

Qué toma: las 'correctas' de la comparación contra la planilla
(core/comparador.py), las que están anotadas y el detector les puso el mismo
tipo, empezando por las más largas.

Por qué no un promedio: el audio de varias llamadas no se puede promediar
muestra a muestra. Cada una tiene la frecuencia un poco distinta y la onda no
arranca en la misma fase, así que al sumarlas se cancelan.

Los WAV no van al repositorio (*.wav está en .gitignore).
"""
import argparse
import csv
import os
import re
import shutil

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import hilbert

from core.comparador import Comparador
from core.descriptores import Analizador
from core.parametros import CALIBRADOS
from core.planilla import leer_vocalizaciones, ubicar_audios

SALIDA = 'extracciones'
MARGEN_MS = 20.0        # silencio que queda a cada lado de la llamada
CONTEXTO_S = 2.0        # audio alrededor para medir el fondo, como el detector
LENTO = 10
SILENCIO_S = 0.3        # entre llamadas, en los todas_juntas
PICO = 10 ** (-1 / 20)  # -1 dBFS

# Limpieza.
N_FFT, HOP = 512, 64    # hop más fino que el del detector: reconstruye mejor
ANCHO_F0_HZ = 2_500.0   # franja que se conserva alrededor de la fundamental
ANCHO_ARM_HZ = 3_500.0  # y alrededor del armónico, que se mueve el doble
EXTRA_S = 0.001         # se estira 1 ms la llamada a cada lado
ARM_MIN_DB = 10.0       # frames donde se considera que hay armónico

# Seguimiento de la línea más allá de lo que tomó el detector: su contorno a
# veces se queda con un pedazo de la llamada (pasa cerca de la franja de ruido
# grave, por ejemplo con la Flat Gol de 35 kHz de 11izq t7, fila 105).
SEGUIR_SALTO_HZ = 1_000.0   # cuánto puede moverse la línea de un frame al otro
SEGUIR_MIN_DB = 8.0         # cuánto tiene que sobresalir para seguir siendo línea
# Cuánto tiene que destacarse la línea de lo que tiene alrededor en ese mismo
# instante, de los dos lados (ver _destaca). Es lo que la separa de la franja
# de ruido grave, que siempre tiene energía pero pareja: sin esto, con la
# Flat Gol de 35 kHz el seguimiento trepaba por el ruido hasta una manchita
# en 41 kHz.
DESTACA_DENTRO_DB = 3.0     # dentro del tramo que marcó el detector
DESTACA_FUERA_DB = 6.0      # para estirarla más allá
SEGUIR_FALLAS = 3           # frames seguidos sin línea para darla por terminada
SEGUIR_MAX_S = 0.15         # como mucho, cuánto se estira para cada lado
# Hueco más largo que se rellena dentro de una misma línea, en frames del
# detector (0.512 ms): una línea débil se corta de a ratos unos milisegundos.
# El pedazo suelto que se colaba en la Flat Gol de 35 kHz estaba a ~8 ms.
HUECO_MAX_FRAMES = 12
# Al estirarla, la línea no puede alejarse más que esto de la frecuencia con
# que termina el contorno del detector de ese lado: la cola de una llamada
# sigue a la misma altura. En la Flat Gol de 35 kHz el seguimiento subía de
# 33 a 37 kHz por el borde de la franja de ruido.
DERIVA_MAX_HZ = 2_500.0
# Recorte final de las puntas: se sacan mientras la línea, promediada en
# ~3.5 ms (mediana móvil de 7 frames), se destaque menos que esto. Frame por
# frame el ruido y una línea débil se mezclan, pero como tramo no: en la
# Flat Gol de 35 kHz el tramo de ruido que se colaba se destacaba 5 dB en la
# mediana, y la línea real más débil de las siete (fila 254), 10 dB.
RECORTE_DB = 7.0

VERSIONES = ('original', 'limpia', 'sintetica')


def _nombre(texto: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', texto).strip('_')


def _fundido(y: np.ndarray, sr: int, ms: float = 2.0) -> np.ndarray:
    """Rampa en las puntas, para que el corte no haga clic en el parlante."""
    n = min(len(y) // 4, int(ms / 1000 * sr))
    if n:
        r = np.linspace(0, 1, n, dtype=np.float32)
        y[:n] *= r
        y[-n:] *= r[::-1]
    return y


def _normalizar(y: np.ndarray) -> np.ndarray:
    p = float(np.abs(y).max())
    return (y / p * PICO).astype(np.float32) if p > 0 else y.astype(np.float32)


def _pico(R: np.ndarray, f: np.ndarray, j: int, centro_hz: float,
          ancho_hz: float):
    """
    (frecuencia, dB) del pico del frame j cerca de centro_hz. La frecuencia se
    afina con una parábola sobre los tres bins del pico: los bins están cada
    0.49 kHz, y sin afinar la versión sintética sube y baja a escalones.
    """
    banda = np.where(np.abs(f - centro_hz) <= ancho_hz)[0]
    p = int(banda[R[banda, j].argmax()])
    d = 0.0
    if 0 < p < len(f) - 1:
        a, b, c = R[p - 1, j], R[p, j], R[p + 1, j]
        den = a - 2 * b + c
        if den < 0:
            d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return float(f[p] + d * (f[1] - f[0])), float(R[p, j])


def _destaca(R: np.ndarray, f: np.ndarray, j: int, fz: float) -> float:
    """
    Cuántos dB está el pico en fz sobre lo que tiene alrededor en el frame j,
    mirando los dos lados por separado (1-4 kHz abajo y 1-4 kHz arriba) y
    quedándose con el peor. Una línea se destaca de los dos lados; el borde
    de arriba de la franja de ruido grave sólo de uno, y sin esto el
    seguimiento se quedaba caminando sobre ese borde.
    """
    d = f - fz
    abajo = (d >= -4_000.0) & (d <= -1_000.0)
    arriba = (d >= 1_000.0) & (d <= 4_000.0)
    p = int(np.abs(d).argmin())
    lados = [np.median(R[m, j]) for m in (abajo, arriba) if m.any()]
    return float(R[p, j] - max(lados)) if lados else 0.0


def _seguir_linea(an: Analizador, k, t_ini: float, t_fin: float):
    """
    La línea de la llamada frame por frame. Arranca del contorno del detector
    y se estira hacia los dos lados:

    * dentro del tramo que marcó el detector [t_ini, t_fin], aunque la línea
      esté débil, con tal de que se destaque un poco de su alrededor
      (DESTACA_DENTRO_DB): el detector ya dijo que la llamada está ahí;
    * fuera de ese tramo, mientras la línea sobresalga SEGUIR_MIN_DB, se
      destaque DESTACA_FUERA_DB y el frame no sea ruido ancho (un golpe pasa
      por todas las frecuencias, y sin este control el seguimiento se lo
      "come").

    Devuelve (instantes, frecuencias en Hz), suavizadas.
    """
    from scipy.ndimage import median_filter
    t, R, f = an.t, an.r_db, an.freqs
    analisis = (f >= CALIBRADOS.analisis_min_hz) & (f <= CALIBRADOS.analisis_max_hz)
    es_ancho = lambda j: (R[analisis, j] > 6.0).mean() > CALIBRADOS.broad_max

    idx = np.clip(np.searchsorted(t, k.t - 1e-9), 0, len(t) - 1)
    pista = {int(j): _pico(R, f, int(j), fz, 500.0)[0] for j, fz in zip(idx, k.f0)}
    i_ini = int(np.searchsorted(t, t_ini - 1e-9))
    i_fin = int(np.searchsorted(t, t_fin - 1e-9))
    max_frames = int(SEGUIR_MAX_S / (t[1] - t[0]))

    for paso, desde in ((-1, int(idx[0])), (1, int(idx[-1]))):
        previa, fallas = pista[desde], 0
        borde = pista[desde]
        j = desde + paso
        while 0 <= j < len(t) and abs(j - desde) <= max_frames:
            en_deteccion = i_ini <= j <= i_fin
            fz, db = _pico(R, f, j, previa, SEGUIR_SALTO_HZ)
            dest = _destaca(R, f, j, fz)
            if abs(fz - borde) > DERIVA_MAX_HZ:
                es_linea = False
            elif en_deteccion:
                es_linea = dest >= DESTACA_DENTRO_DB
            else:
                es_linea = db >= SEGUIR_MIN_DB and dest >= DESTACA_FUERA_DB
            if not es_ancho(j) and es_linea:
                pista[j] = previa = fz
                fallas = 0
            elif not en_deteccion:
                fallas += 1
                if fallas >= SEGUIR_FALLAS:
                    break
            j += paso

    cols = np.array(sorted(pista))
    # Sólo el tramo continuo que contiene al contorno del detector: dentro de
    # la detección no se corta al no encontrar línea, y sin esto un pedazo
    # suelto unos milisegundos antes quedaba unido al resto rellenando el
    # hueco del medio. Huecos de hasta HUECO_MAX_FRAMES sí se rellenan.
    cortes = np.where(np.diff(cols) > HUECO_MAX_FRAMES)[0] + 1
    centro = int(idx[len(idx) // 2])
    for tramo in np.split(cols, cortes):
        if tramo[0] <= centro <= tramo[-1]:
            cols = tramo
            break
    # Rellena los huecos que dejan los frames saltados.
    todos = np.arange(cols[0], cols[-1] + 1)
    f0 = np.interp(todos, cols, [pista[c] for c in cols])

    # Recorta las puntas que no se destacan como tramo (ver RECORTE_DB), sin
    # meterse en lo que encontró el propio detector. Se corta desde el último
    # punto flojo antes del contorno (y el primero después), no avanzando
    # desde la punta: si no, un frame suelto que pasa justo en la punta
    # salvaba a todo el tramo de ruido.
    dest = median_filter(np.array([_destaca(R, f, int(j), fz)
                                   for j, fz in zip(todos, f0)]), size=7,
                         mode='nearest')
    flojo = dest < RECORTE_DB
    antes = np.where(flojo & (todos < idx[0]))[0]
    despues = np.where(flojo & (todos > idx[-1]))[0]
    a = int(antes.max()) + 1 if len(antes) else 0
    b = int(despues.min()) - 1 if len(despues) else len(todos) - 1
    todos, f0 = todos[a:b + 1], f0[a:b + 1]

    f0 = uniform_filter1d(median_filter(f0, size=5, mode='nearest'), 5,
                          mode='nearest')
    return t[todos], f0


def limpiar(ruta: str, t_ini: float, t_fin: float, tiene_armonico: bool):
    """
    Devuelve (original, limpia, sintética, sr) del tramo [t_ini, t_fin] más
    MARGEN_MS a cada lado, o None si no se pudo seguir la llamada.
    """
    info = sf.info(ruta)
    sr = info.samplerate

    # El contorno se mide como lo mide el detector: con el fondo de los
    # segundos de alrededor, no sólo del recorte.
    c0 = max(0, int((t_ini - CONTEXTO_S) * sr))
    c1 = min(info.frames, int((t_fin + CONTEXTO_S) * sr))
    ctx, _ = sf.read(ruta, start=c0, stop=c1, dtype='float32', always_2d=True)
    ctx = ctx.mean(axis=1)
    an = Analizador(ctx, sr, c0 / sr, par=CALIBRADOS)
    k = an.contorno((t_ini + t_fin) / 2)
    if k is None:
        return None
    lt, lf = _seguir_linea(an, k, t_ini, t_fin)

    # Cuánto suena el armónico en cada frame de la línea, en dB sobre el fondo.
    tol = CALIBRADOS.tol_armonico
    larm = np.array([
        an.r_db[(an.freqs >= 2 * fz * (1 - tol)) & (an.freqs <= 2 * fz * (1 + tol)),
                int(np.searchsorted(an.t, tz - 1e-9))].max(initial=-99.0)
        for tz, fz in zip(lt, lf)])

    # El recorte: la línea entera más el margen.
    m = MARGEN_MS / 1000
    r0 = max(c0, int((min(t_ini, lt[0]) - m) * sr))
    r1 = min(c1, int((max(t_fin, lt[-1]) + m) * sr))
    x = ctx[r0 - c0:r1 - c0].copy()
    t0 = r0 / sr

    # Máscara tiempo-frecuencia alrededor de la línea de la llamada.
    D = librosa.stft(x, n_fft=N_FFT, hop_length=HOP, window='hann', center=True)
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    tf = t0 + np.arange(D.shape[1]) * HOP / sr
    dentro = (tf >= lt[0] - EXTRA_S) & (tf <= lt[-1] + EXTRA_S)
    f0 = np.interp(tf, lt, lf)
    arm = np.interp(tf, lt, larm)

    m_f0 = (np.abs(f[:, None] - f0[None, :]) <= ANCHO_F0_HZ) & dentro[None, :]
    m_arm = np.zeros_like(m_f0)
    if tiene_armonico:
        m_arm = ((np.abs(f[:, None] - 2 * f0[None, :]) <= ANCHO_ARM_HZ)
                 & (dentro & (arm >= ARM_MIN_DB))[None, :])
    # Bordes suaves: una máscara a escalón deja un "gorjeo" metálico.
    suave = lambda mk: np.clip(gaussian_filter(mk.astype(np.float32), (1.0, 1.0)), 0, 1)
    fund = librosa.istft(D * suave(m_f0), hop_length=HOP, window='hann',
                         center=True, length=len(x))
    armo = librosa.istft(D * suave(m_arm), hop_length=HOP, window='hann',
                         center=True, length=len(x))
    limpia = fund + armo

    # Síntesis: un tono que sigue la frecuencia medida, con la envolvente de
    # la versión limpia (suavizada 0.5 ms), y el armónico al doble.
    ts = t0 + np.arange(len(x)) / sr
    f0s = np.interp(ts, lt, lf)
    fase = 2 * np.pi * np.cumsum(f0s) / sr
    env = lambda s: uniform_filter1d(np.abs(hilbert(s)), max(1, int(0.0005 * sr)))
    sintetica = env(fund) * np.sin(fase)
    if tiene_armonico:
        sintetica += env(armo) * np.sin(2 * fase)

    dur_linea_ms = (lt[-1] - lt[0]) * 1000.0 + (an.t[1] - an.t[0]) * 1000.0
    return (_fundido(x.astype(np.float32), sr),
            _fundido(limpia.astype(np.float32), sr),
            _fundido(sintetica.astype(np.float32), sr), sr, dur_linea_ms)


def _imagen(ejemplos, destino: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(ejemplos), 3, figsize=(15, 3.2 * len(ejemplos)),
                             squeeze=False, constrained_layout=True)
    for fila, (base, señales, sr) in zip(axes, ejemplos):
        for ax, nombre, y in zip(fila, VERSIONES, señales):
            S = np.abs(librosa.stft(y, n_fft=512, hop_length=64)) ** 2
            db = 10 * np.log10(S + 1e-12)
            f = librosa.fft_frequencies(sr=sr, n_fft=512) / 1000
            t = np.arange(db.shape[1]) * 64 / sr * 1000
            b = (f >= 10) & (f <= 120)
            ref = np.percentile(10 * np.log10(np.abs(librosa.stft(señales[0], n_fft=512,
                                                                   hop_length=64)) ** 2 + 1e-12), 99.9)
            ax.pcolormesh(t, f[b], db[b], shading='nearest', cmap='magma',
                          vmin=ref - 60, vmax=ref)
            ax.set_title(f'{nombre} · {base}', fontsize=8)
            ax.set_ylabel('kHz')
            ax.set_xlabel('ms')
    fig.savefig(destino, dpi=90)
    plt.close(fig)


def extraer(tipo: str, min_ms: float, maximo: int, lento: int,
            salida: str) -> None:
    print('Corriendo la comparación contra la planilla (un minuto y algo)…',
          flush=True)
    res = Comparador().comparar()
    rutas = ubicar_audios(leer_vocalizaciones())

    casos = [c for c in res.casos
             if c.estado == 'correcta' and c.t_detectado is not None
             and (tipo == 'todas' or c.tipo_detectado == tipo)
             and c.duracion_ms > min_ms]
    casos.sort(key=lambda c: -c.duracion_ms)    # las más largas primero
    if maximo:
        casos = casos[:maximo]
    if not casos:
        print(f'No hay vocalizaciones correctas de tipo {tipo!r} que duren '
              f'más de {min_ms:g} ms.')
        return

    carpeta = os.path.join(salida, _nombre(tipo))
    if os.path.isdir(carpeta):      # sin restos de una extracción anterior
        shutil.rmtree(carpeta)
    for v in VERSIONES + ('para_escuchar',):
        os.makedirs(os.path.join(carpeta, v), exist_ok=True)

    juntas = {v: [] for v in VERSIONES}
    sr_comun, filas, ejemplos, saltadas = None, [], [], []
    for c in casos:
        r = limpiar(rutas[c.sesion], c.t_detectado,
                    c.t_detectado + c.duracion_ms / 1000,
                    tiene_armonico=c.tipo_detectado in ('harmonic', 'dudosa'))
        m, s = divmod(c.t_detectado, 60)
        base = _nombre(f'{c.sesion}_{int(m)}m{s:05.2f}s_fila{c.fila_excel}')
        if r is None:
            saltadas.append(base)
            continue
        *señales, sr, dur_limpia = r
        señales = [_normalizar(y) for y in señales]
        for v, y in zip(VERSIONES, señales):
            sf.write(os.path.join(carpeta, v, base + '.wav'), y, sr, subtype='PCM_16')
            sf.write(os.path.join(carpeta, 'para_escuchar', f'{base}_{v}_{lento}x.wav'),
                     y, sr // lento, subtype='PCM_16')
        sr_comun = sr_comun or sr
        if sr == sr_comun:
            for v, y in zip(VERSIONES, señales):
                juntas[v] += [y, np.zeros(int(SILENCIO_S * sr), dtype=np.float32)]
        if len(ejemplos) < 8:
            ejemplos.append((base, señales, sr))
        filas.append([base + '.wav', c.sesion, f'{int(m)}:{s:05.2f}',
                      round(c.t_detectado, 3), c.fila_excel, c.tipo_planilla,
                      c.tipo_detectado, round(c.duracion_ms, 1),
                      round(dur_limpia, 1), round(c.f0_khz, 1),
                      round(c.snr_db, 1)])

    for v in VERSIONES:
        if juntas[v]:
            todo = np.concatenate(juntas[v])
            sf.write(os.path.join(carpeta, f'todas_juntas_{v}.wav'), todo,
                     sr_comun, subtype='PCM_16')
            sf.write(os.path.join(carpeta, 'para_escuchar',
                                  f'todas_juntas_{v}_{lento}x.wav'),
                     todo, sr_comun // lento, subtype='PCM_16')
    with open(os.path.join(carpeta, 'indice.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['archivo', 'sesion', 'momento', 'inicio_s', 'fila_excel',
                    'tipo_planilla', 'tipo_detector', 'duracion_detector_ms',
                    'duracion_limpia_ms', 'f0_khz', 'snr_db'])
        w.writerows(filas)
    if ejemplos:
        _imagen(ejemplos, os.path.join(carpeta, 'comparacion.png'))

    print(f'{len(filas)} vocalizaciones de tipo {tipo!r} en {carpeta}{os.sep}')
    for fila in filas:
        aviso = ('   ← la limpia quedó bastante más corta: llamada débil'
                 if fila[8] < 0.6 * fila[7] else '')
        print(f'  {fila[0]}  ·  detector {fila[7]} ms, limpia {fila[8]} ms  ·  '
              f'{fila[9]} kHz  ·  {fila[10]} dB{aviso}')
    if saltadas:
        print(f'No se pudo seguir la línea de {len(saltadas)}: {", ".join(saltadas)}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--tipo', default='Flat Gol',
                   help="Flat, FM, harmonic, 'Flat Gol' o todas (por defecto Flat Gol)")
    p.add_argument('--min-ms', type=float, default=0.0,
                   help='sólo las que duran más que esto')
    p.add_argument('--max', type=int, default=0,
                   help='cuántas como mucho, empezando por las más largas (0 = todas)')
    p.add_argument('--lento', type=int, default=LENTO,
                   help='cuántas veces más lentas las versiones para escuchar')
    p.add_argument('--salida', default=SALIDA)
    a = p.parse_args()
    extraer(a.tipo, a.min_ms, a.max, a.lento, a.salida)


if __name__ == '__main__':
    main()
