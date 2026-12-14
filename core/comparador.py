"""
Compara lo que detecta el programa contra lo anotado a mano en la planilla.

Corre el detector sobre cada audio que se pueda cruzar con la planilla y
cuenta cuántas vocalizaciones encontró, cuántas se le escaparon, cuántas
clasificó bien y cuántas reportó de más. (Reemplaza al viejo script
`analisis/evaluar_barrido.py`, que se borró.)

Para qué sirve
--------------
Los umbrales del detector se pueden mover desde el programa
(`core/parametros.py`). Esto es lo que cierra el ciclo: se cambia un umbral,
se vuelve a correr la comparación, y se ve si mejoró o empeoró en números en
vez de a ojo.

Cómo se decide que una detección "es" una anotación
---------------------------------------------------
Por cercanía en el tiempo: si el comienzo de la detección cae a menos de
`tol_s` del instante anotado, son la misma. Cuando hay varias candidatas se
toma la más cercana, y cada detección se usa una sola vez — si no, dos
anotaciones seguidas podrían reclamar la misma detección y el recuento daría
mejor de lo que es.

Qué se cuenta como falso positivo
---------------------------------
Una detección que no se aparea con ninguna anotación. Es la medida honesta
sólo si la planilla es exhaustiva — y lo es por intención: quien anotó buscó
marcar todas. Las excepciones comprobadas a mano viven en
`ANOTACIONES_EXTRA` de `core/planilla.py` y no se cuentan como error.
"""
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from core.clasificador import (DUDOSA, TIPOS, TIPOS_DETECTOR, agrupar, coincide,
                               tipo_planilla)
from core.parametros import CALIBRADOS, Parametros
from core.planilla import (ANOTACIONES_EXTRA, CORRECCIONES_TIPO,
                           Vocalizacion as Anotacion, leer_vocalizaciones,
                           ubicar_audios)
from core.tipo_detector import DetectorTipos, Vocalizacion

# Cuánto puede separarse una detección de la marca para contarlas la misma.
# La planilla está anotada a mano mirando el video, así que medio segundo es
# la precisión razonable a esperar; con menos se empiezan a perder pares
# buenos y con más se empiezan a aparear llamadas vecinas.
TOL_S = 0.30


def _detectar_sesion(ruta: str, par: Parametros) -> List[Vocalizacion]:
    """Lo que corre cada proceso en la comparación en paralelo. Va a nivel de
    módulo porque en Windows los procesos nuevos sólo pueden llamar funciones
    que se puedan importar."""
    y, sr = sf.read(ruta, dtype='float32')
    return DetectorTipos(par).detectar(y, sr)


@dataclass
class Caso:
    """Una fila del resultado: qué decía la planilla y qué dijo el detector."""
    sesion: str
    archivo: str
    t_s: float                        # instante anotado, o detectado si es extra
    tipo_planilla: Optional[str]      # None si el detector encontró algo de más
    tipo_detectado: Optional[str]     # None si no la encontró
    duracion_ms: float = 0.0
    f0_khz: float = 0.0
    snr_db: float = 0.0
    motivo: str = ''
    fila_excel: Optional[int] = None
    t_detectado: Optional[float] = None   # dónde empieza la detección, si la hay
    # La duración que anotó la planilla (Duration_aprox), si la anotó. Sirve
    # para filtrar por duración las que el detector no encontró, que no
    # tienen duración medida.
    duracion_planilla_ms: Optional[float] = None

    @property
    def duracion_para_filtrar(self) -> Optional[float]:
        """La medida por el detector si la hay; si no, la de la planilla."""
        if self.duracion_ms:
            return self.duracion_ms
        d = self.duracion_planilla_ms
        return d if d is not None and d == d else None    # d == d: no es NaN

    @property
    def estado(self) -> str:
        """
        'dudosa' es un tipo más: se cuenta como cualquier otro. Si no está en
        la planilla es un falso positivo, y si la planilla dice otro tipo es
        'tipo distinto' (la planilla no tiene 'dudosa', así que nunca
        coincide). 'tipo distinto' puede ser un error de la planilla: las que
        se confirmen a mano van a CORRECCIONES_TIPO de core/planilla.py.
        """
        if self.tipo_planilla is None:
            return 'falso positivo'
        if self.tipo_detectado is None:
            return 'no encontrada'
        if coincide(self.tipo_detectado, self.tipo_planilla):
            return 'correcta'
        return 'tipo distinto'

    @property
    def es_error(self) -> bool:
        return self.estado != 'correcta'


@dataclass
class Resultado:
    """Lo que devuelve una comparación completa."""
    parametros: Parametros
    casos: List[Caso] = field(default_factory=list)
    sesiones: List[str] = field(default_factory=list)
    sin_audio: List[str] = field(default_factory=list)
    extras_confirmados: int = 0

    # ── Conteos ─────────────────────────────────────────────────────────────

    @property
    def anotadas(self) -> int:
        return sum(1 for c in self.casos if c.tipo_planilla is not None)

    @property
    def encontradas(self) -> int:
        return sum(1 for c in self.casos
                   if c.tipo_planilla is not None and c.tipo_detectado is not None)

    @property
    def perdidas(self) -> int:
        return self.anotadas - self.encontradas

    @property
    def correctas(self) -> int:
        return sum(1 for c in self.casos if c.estado == 'correcta')

    @property
    def tipo_distinto(self) -> int:
        return sum(1 for c in self.casos if c.estado == 'tipo distinto')

    @property
    def dudosas(self) -> int:
        """Cuántas detecciones salieron con tipo dudosa."""
        return sum(1 for c in self.casos if c.tipo_detectado == DUDOSA)

    @property
    def dudosas_sin_anotar(self) -> int:
        """Dudosas que no están en la planilla (cuentan como falso positivo)."""
        return sum(1 for c in self.casos
                   if c.tipo_detectado == DUDOSA and c.tipo_planilla is None)

    def dudosas_segun_planilla(self) -> Dict[str, int]:
        """Qué dice la planilla de las que el detector llamó dudosa."""
        cuenta = Counter((c.tipo_planilla or 'no está en la planilla')
                         for c in self.casos if c.tipo_detectado == DUDOSA)
        return dict(cuenta.most_common())

    @property
    def falsos_positivos(self) -> int:
        return sum(1 for c in self.casos if c.estado == 'falso positivo')

    @property
    def detecciones(self) -> int:
        """Todo lo que el detector reporta, dudosas incluidas."""
        return self.encontradas + self.falsos_positivos + self.extras_confirmados

    # ── Porcentajes ─────────────────────────────────────────────────────────

    def _pct(self, num: int, den: int) -> float:
        return 100.0 * num / den if den else 0.0

    @property
    def recall(self) -> float:
        """De lo anotado, cuánto encontró."""
        return self._pct(self.encontradas, self.anotadas)

    @property
    def precision(self) -> float:
        """De lo que reporta, cuánto coincide con una anotación."""
        return self._pct(self.encontradas, self.detecciones)

    @property
    def acierto_de_tipo(self) -> float:
        """De las que encontró, a cuántas les puso bien el tipo."""
        return self._pct(self.correctas, self.encontradas)

    @property
    def acierto_total(self) -> float:
        """De lo anotado, cuánto encontró Y clasificó bien. El más exigente."""
        return self._pct(self.correctas, self.anotadas)

    def recall_por_tipo(self) -> Dict[str, Tuple[int, int]]:
        """{tipo: (correctas, total anotadas)}."""
        out: Dict[str, Tuple[int, int]] = {}
        for t in TIPOS:
            de_ese = [c for c in self.casos if c.tipo_planilla == t]
            out[t] = (sum(1 for c in de_ese if c.estado == 'correcta'), len(de_ese))
        return out

    def matriz(self) -> Dict[str, Dict[str, int]]:
        """
        {tipo anotado: {tipo detectado o 'no encontrada': cuántas}}.

        Las filas son los tipos de la planilla; las columnas, los del
        detector, que tiene dos más (Flat Gol y dudosa).
        """
        m = {t: {**{u: 0 for u in TIPOS_DETECTOR}, 'no encontrada': 0}
             for t in TIPOS}
        for c in self.casos:
            if c.tipo_planilla is None:
                continue
            m[c.tipo_planilla][c.tipo_detectado or 'no encontrada'] += 1
        return m

    def resumen(self) -> str:
        """Una línea para la barra de estado."""
        return (f'{self.encontradas}/{self.anotadas} encontradas '
                f'({self.recall:.0f}%) · {self.correctas} bien clasificadas '
                f'({self.acierto_total:.0f}% del total) · '
                f'{self.tipo_distinto} tipo distinto · '
                f'{self.falsos_positivos} falsos positivos · '
                f'{self.dudosas} dudosas')


class Comparador:
    """Corre el detector sobre las sesiones de la planilla y cruza resultados."""

    def __init__(self, par: Parametros = CALIBRADOS, tol_s: float = TOL_S,
                 procesos: Optional[int] = None):
        self.par = par
        self.tol_s = tol_s
        # Cuántas sesiones se procesan a la vez. Por defecto, todos los
        # núcleos menos uno, para que el programa siga respondiendo. Con 1 se
        # procesa de a una, como antes.
        self.procesos = procesos if procesos else max(1, (os.cpu_count() or 2) - 1)

    def comparar(
        self,
        carpeta_excel: str = 'excel',
        raiz_audios: str = 'audios',
        path_registro: Optional[str] = None,
        path_xmaze: Optional[str] = None,
        progreso_cb: Optional[Callable[[int, str], None]] = None,
        abortar_cb: Optional[Callable[[], bool]] = None,
    ) -> Resultado:
        """
        `progreso_cb(porcentaje, texto)` se llama al empezar cada sesión, y
        `abortar_cb()` se consulta entre sesiones para poder cortar: el barrido
        de veinte audios de dos minutos tarda varios minutos.
        """
        anotaciones = leer_vocalizaciones(carpeta_excel,
                                          path_registro=path_registro,
                                          path_xmaze=path_xmaze)
        rutas = ubicar_audios(anotaciones, raiz_audios)

        por_sesion: Dict[str, List[Anotacion]] = {}
        for a in anotaciones:
            por_sesion.setdefault(a.sesion.id, []).append(a)

        res = Resultado(parametros=self.par)
        res.sin_audio = sorted(s for s, v in por_sesion.items() if not rutas.get(s))
        con_audio = sorted(s for s in por_sesion if rutas.get(s))
        res.sesiones = con_audio

        detectadas = None
        if self.procesos > 1 and len(con_audio) > 1:
            try:
                detectadas = self._detectar_en_paralelo(
                    con_audio, rutas, progreso_cb, abortar_cb)
            except (OSError, RuntimeError, BrokenProcessPool):
                detectadas = None    # se sigue de a una, como antes

        if detectadas is None:
            detectadas = {}
            detector = DetectorTipos(self.par)
            for i, sid in enumerate(con_audio):
                if abortar_cb and abortar_cb():
                    break
                if progreso_cb:
                    progreso_cb(int(100 * i / max(len(con_audio), 1)), sid)
                y, sr = sf.read(rutas[sid], dtype='float32')
                detectadas[sid] = detector.detectar(y, sr, abort_cb=abortar_cb)

        # El cruce va siempre en el mismo orden, termine primero la sesión
        # que termine: así el resultado no depende de cuántos procesos hubo.
        for sid in con_audio:
            if sid in detectadas:
                self._cruzar(res, sid, rutas[sid], por_sesion[sid],
                             detectadas[sid])

        if progreso_cb:
            progreso_cb(100, 'listo')
        res.casos.sort(key=lambda c: (c.sesion, c.t_s))
        return res

    def _detectar_en_paralelo(self, sesiones, rutas, progreso_cb, abortar_cb):
        """
        Corre el detector sobre varias sesiones a la vez, una por proceso.

        Cada sesión es independiente de las demás, así que repartirlas entre
        los núcleos de la máquina no cambia nada del resultado, sólo el tiempo.
        Si se pide cortar, se cancelan las que no empezaron; las que ya están
        corriendo terminan su audio (unos segundos) en segundo plano.
        """
        ex = ProcessPoolExecutor(max_workers=min(self.procesos, len(sesiones)))
        salida = {}
        try:
            futuros = {ex.submit(_detectar_sesion, rutas[sid], self.par): sid
                       for sid in sesiones}
            for hechas, fut in enumerate(as_completed(futuros), 1):
                if abortar_cb and abortar_cb():
                    break
                sid = futuros[fut]
                salida[sid] = fut.result()
                if progreso_cb:
                    progreso_cb(int(100 * hechas / len(sesiones)),
                                f'{hechas}/{len(sesiones)} · {sid}')
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        return salida

    # ── Interno ─────────────────────────────────────────────────────────────

    def _cruzar(self, res: Resultado, sid: str, ruta: str,
                anotadas: List[Anotacion],
                detectadas: List[Vocalizacion]) -> None:
        import os
        archivo = os.path.basename(ruta)
        usadas: set = set()

        rata = anotadas[0].sesion.rata
        trial = anotadas[0].sesion.trial
        correcciones = [e for e in CORRECCIONES_TIPO
                        if e['rata'] == rata and e['trial'] == trial]

        for a in sorted(anotadas, key=lambda x: x.t_s):
            tipo_real = tipo_planilla(a.tipo, a.duracion_ms, self.par)
            # Un tipo que se confirmó a mano que la planilla anotó mal.
            for e in correcciones:
                if abs(e['t_s'] - a.t_s) <= 0.05:
                    tipo_real = agrupar(e['tipo'])
            cerca = [(abs(d.inicio_s - a.t_s), i)
                     for i, d in enumerate(detectadas)
                     if i not in usadas and abs(d.inicio_s - a.t_s) <= self.tol_s]
            if not cerca:
                res.casos.append(Caso(
                    sesion=sid, archivo=archivo, t_s=a.t_s,
                    tipo_planilla=tipo_real, tipo_detectado=None,
                    fila_excel=a.fila, duracion_planilla_ms=a.duracion_ms))
                continue
            _, i = min(cerca)
            usadas.add(i)
            d = detectadas[i]
            res.casos.append(Caso(
                sesion=sid, archivo=archivo, t_s=a.t_s,
                tipo_planilla=tipo_real, tipo_detectado=d.tipo,
                duracion_ms=d.duracion_ms, f0_khz=d.f0_khz, snr_db=d.snr_db,
                motivo=d.motivo, fila_excel=a.fila, t_detectado=d.inicio_s,
                duracion_planilla_ms=a.duracion_ms))

        # Lo que el detector reportó y no se apareó con nada.
        tolerados = [e['t_s'] for e in ANOTACIONES_EXTRA
                     if e['rata'] == rata and e['trial'] == trial]

        for i, d in enumerate(detectadas):
            if i in usadas:
                continue
            if any(abs(d.inicio_s - t) <= self.tol_s for t in tolerados):
                # Vocalización real que quedó sin anotar, confirmada a mano.
                res.extras_confirmados += 1
                continue
            res.casos.append(Caso(
                sesion=sid, archivo=archivo, t_s=d.inicio_s,
                tipo_planilla=None, tipo_detectado=d.tipo,
                duracion_ms=d.duracion_ms, f0_khz=d.f0_khz, snr_db=d.snr_db,
                motivo=d.motivo, t_detectado=d.inicio_s))
