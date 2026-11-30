"""
Los dos modos del programa, para mostrarle a la cátedra las dos versiones y
que elija.

    python main.py            → modo "todo" (el de siempre)
    python main.py --todo     → lo mismo, explícito
    python main.py --limpio   → modo "limpio"

Qué cambia
----------
En las dos, lo que cae en una franja de ruido (ZONAS_RUIDO_KHZ de
core/revision.py, 40-44 y 64-66 kHz) sale como 'dudosa' para revisar a mano.

* **todo**: se reportan todas esas dudosas.
* **limpio**: se descartan las que tienen menos de UMBRAL_LIMPIO_DB de
  fuerza; las fuertes siguen saliendo como dudosas.

Medido con la planilla del 2026-11-02 (364 anotadas), en 40-44 kHz hay 32
detecciones anotadas y 117 sin anotar. Dejando sólo las de 24 dB o más
quedan 8 y 8: se sacan 109 de las 117 sin anotar y se conservan las más
fuertes (por ejemplo una Flat Gol de 29.5 dB y una FM de 43 dB), a cambio
de perder 24 anotadas débiles.

Por qué una variable de entorno y no una variable del módulo: la
comparación corre en varios procesos, y cada proceso nuevo importa los
módulos de cero. Las variables de entorno sí las heredan.
"""
import os

TODO = 'todo'
LIMPIO = 'limpio'
VARIABLE = 'USV_MODO'

UMBRAL_LIMPIO_DB = 24.0

DESCRIPCION = {
    TODO: 'modo TODO: todas las dudosas de la zona de ruido',
    LIMPIO: (f'modo LIMPIO: sin las detecciones de menos de '
             f'{UMBRAL_LIMPIO_DB:g} dB en la zona de ruido'),
}


def actual() -> str:
    m = os.environ.get(VARIABLE, TODO).strip().lower()
    return m if m in DESCRIPCION else TODO


def elegir_desde_argumentos(argv) -> str:
    """Lee --todo / --limpio de la línea de comandos y fija el modo.
    Hay que llamarla antes de importar core.parametros."""
    if '--limpio' in argv:
        os.environ[VARIABLE] = LIMPIO
    elif '--todo' in argv:
        os.environ[VARIABLE] = TODO
    return actual()


def umbral_zona_ruido_db() -> float:
    """Fuerza mínima para conservar una detección en zona de ruido."""
    return UMBRAL_LIMPIO_DB if actual() == LIMPIO else 0.0
