"""
Clasificación de una vocalización en su tipo.

Es un árbol de decisión escrito a mano, no un modelo entrenado. La razón es
que las clases chicas tienen 9 y 10 ejemplos: con eso no se entrena nada, y
en cambio las definiciones de la cátedra ya están escritas como reglas
("frecuencia prácticamente constante", "barrido", "armónicos sí/no"), así que
conviene implementarlas tal cual. Además así cada decisión se puede explicar
mirando dos números, que es lo que permite discutirla con quien anotó.

    ¿hay energía en 2·f0 en buena parte de la llamada?
      no  →  ¿el contorno se mantiene plano?    sí → Flat      no → FM
      sí  →  ¿la fundamental está modulada?     no → harmonic  sí → complex_harmonic

Por qué el detector entrega tres tipos y no cuatro
--------------------------------------------------
La planilla distingue `harmonic` de `complex_harmonic`, pero esa distinción
es la única de las cuatro que no está definida en la hoja Explicación, y
medida sobre el audio las dos clases se superponen: separarlas costaba la
mitad de los aciertos del detector. Por decisión del usuario se las reporta
juntas bajo `harmonic`.

La rama sigue implementada y el clasificador la calcula igual: lo único que
cambia es que `AGRUPAR_ARMONICAS` colapsa las dos etiquetas al salir. Si la
cátedra define el criterio, se pone en False y vuelven a distinguirse sin
tocar nada más.
"""
from dataclasses import dataclass
from typing import Optional

from core.descriptores import Descriptores
from core.parametros import CALIBRADOS, Parametros
from core.revision import ZONAS_RUIDO_KHZ, en_zona_ruido

_ZONAS_TEXTO = ' y '.join(f'{lo:g}-{hi:g}' for lo, hi in ZONAS_RUIDO_KHZ)


# Los cuatro tipos tal como los anotó la cátedra.
TIPOS_PLANILLA = ('Flat', 'FM', 'harmonic', 'complex_harmonic')

# Si está activo, `harmonic` y `complex_harmonic` salen como una sola clase.
AGRUPAR_ARMONICAS = True

FLAT_GOL = 'Flat Gol'
DUDOSA = 'dudosa'

# Los tipos con los que se compara contra la planilla (las filas de la
# matriz). 'Flat Gol' es su propio tipo: una Flat fuerte y larga. La planilla
# no tiene esa columna, pero sí la duración de cada llamada, así que una Flat
# anotada que dura flat_gol_min_ms o más se cuenta como Flat Gol (ver
# tipo_planilla).
TIPOS = (('Flat', 'FM', 'harmonic', FLAT_GOL) if AGRUPAR_ARMONICAS
         else TIPOS_PLANILLA + (FLAT_GOL,))

# 'dudosa' sólo la da el detector: tiene armónico, pero el trazo de arriba
# suena más que el de abajo, y en una armónica de verdad la fundamental
# (abajo) suena igual o más. Queda para revisar a mano si es harmonic o no.
# Ver dudosa_margen_db.
TIPOS_DETECTOR = TIPOS + (DUDOSA,)


def agrupar(tipo: str) -> str:
    """Lleva una etiqueta de la planilla a la taxonomía que usa el detector."""
    if AGRUPAR_ARMONICAS and tipo == 'complex_harmonic':
        return 'harmonic'
    return tipo


def tipo_planilla(tipo: str, duracion_ms: Optional[float],
                  par: Parametros = CALIBRADOS) -> str:
    """
    El tipo de una llamada anotada, en la taxonomía del detector: una Flat
    anotada con flat_gol_min_ms o más de duración es Flat Gol.
    """
    tipo = agrupar(tipo)
    if (tipo == 'Flat' and duracion_ms is not None and duracion_ms == duracion_ms
            and duracion_ms >= par.flat_gol_min_ms):
        return FLAT_GOL
    return tipo


def coincide(detectado: str, planilla: str) -> bool:
    """¿El tipo que dio el detector es el que dice la planilla?"""
    return detectado == agrupar(planilla)


# Los cortes no viven acá: están en core/parametros.py junto con la medición
# que justifica cada uno, para poder moverlos desde el programa y volver a
# validar contra la planilla.


@dataclass
class Resultado:
    tipo: str
    motivo: str          # por qué se decidió así, en palabras


def _modulacion(d: Descriptores) -> float:
    """Cuánto se aparta el contorno de una línea recta y quieta."""
    return d.recorrido_khz + 2.0 * d.residuo_khz


def clasificar(d: Optional[Descriptores],
               par: Parametros = CALIBRADOS) -> Optional[Resultado]:
    """
    Devuelve el tipo de la llamada, o None si no hay nada que clasificar.

    `d` viene de Analizador.medir(); es None cuando en ese instante no se
    encontró ninguna llamada.
    """
    if d is None or d.n_frames < 3:
        return None

    # Frecuencia en una franja de ruido de fondo: no se descarta, pero queda
    # como dudosa para revisar a mano. Ahí cae más de la mitad de lo que el
    # detector reporta y no está en la planilla, y una de cada diez llamadas
    # reales: no se puede decidir solo. Ver ZONAS_RUIDO_KHZ en core/revision.py.
    if en_zona_ruido(d.f0_mediana_khz):
        return Resultado(DUDOSA,
                         f'frecuencia {d.f0_mediana_khz:.1f} kHz, en zona de '
                         f'ruido ({_ZONAS_TEXTO} kHz): revisar a mano')

    # El armónico que cuenta es el propio de la llamada: el que no se repite
    # a los costados (ver control_arm_hasta_ms en core/parametros.py).
    arm = (d.frac_armonico_propio if d.frac_armonico_propio is not None
           else d.frac_armonico)
    if arm >= par.corte_armonico:
        dif = d.arriba_menos_abajo_db
        if dif == dif and dif > par.dudosa_margen_db:   # dif == dif: no es NaN
            return Resultado(DUDOSA,
                             f'armónico en {arm:.0%} de los frames, '
                             f'pero el de arriba suena {dif:.1f} dB más que el '
                             'de abajo')
        if AGRUPAR_ARMONICAS:
            return Resultado('harmonic',
                             f'armónico en {arm:.0%} de los frames')
        m = _modulacion(d)
        if m <= par.corte_modulacion:
            return Resultado('harmonic',
                             f'armónico en {arm:.0%} de los frames, '
                             f'modulación {m:.2f} ≤ {par.corte_modulacion}')
        return Resultado('complex_harmonic',
                         f'armónico en {arm:.0%} de los frames, '
                         f'modulación {m:.2f} > {par.corte_modulacion}')

    # Flat Gol: una Flat fuerte y larga. Se le deja variar la frecuencia un
    # poco más que a una Flat común, pero no tanto como a una FM.
    if (d.duracion_ms >= par.flat_gol_min_ms and
            d.snr_max_db >= par.flat_gol_snr_db and
            d.desvio_khz <= par.flat_gol_max_desvio_khz):
        return Resultado(FLAT_GOL,
                         f'sin armónico, {d.duracion_ms:.0f} ms ≥ '
                         f'{par.flat_gol_min_ms:g}, {d.snr_max_db:.0f} dB ≥ '
                         f'{par.flat_gol_snr_db:g}, desvío {d.desvio_khz:.2f} ≤ '
                         f'{par.flat_gol_max_desvio_khz:g} kHz')

    if par.corte_desvio_fm == par.corte_desvio_fm and par.corte_desvio_fm < float('inf'):
        if d.desvio_khz <= par.corte_desvio_fm:
            return Resultado('Flat',
                             f'sin armónico, desvío {d.desvio_khz:.2f} kHz '
                             f'≤ {par.corte_desvio_fm}')
        return Resultado('FM',
                         f'sin armónico, desvío {d.desvio_khz:.2f} kHz '
                         f'> {par.corte_desvio_fm}')

    if d.recorrido_khz <= par.corte_recorrido_fm:
        return Resultado('Flat',
                         f'sin armónico, recorrido {d.recorrido_khz:.2f} kHz '
                         f'≤ {par.corte_recorrido_fm}')
    return Resultado('FM',
                     f'sin armónico, recorrido {d.recorrido_khz:.2f} kHz '
                     f'> {par.corte_recorrido_fm}')
