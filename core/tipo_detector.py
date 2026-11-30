"""
Detección y clasificación de vocalizaciones en todo un audio.

Reemplaza a los dos detectores anteriores (core/usv_detector.py y
core/strong_detector.py). La diferencia no es de ajuste sino de qué buscan:

* `usv_detector` exigía energía simultánea en dos bandas fijas (48-65 y
  80-110 kHz). Eso pide armónico obligatorio y pierde toda llamada simple.
* `strong_detector` pedía concentración ≥ 0.75 alrededor de un único pico,
  más `flat_only` y `veto_doble`. Medido sobre las 217 vocalizaciones
  anotadas por la cátedra, el 92% tiene la energía repartida en dos bandas
  (fundamental ~50 kHz y armónico ~100 kHz) y nunca llega a esa
  concentración: ese detector estaba construido para encontrar los flats
  sueltos y descartar el resto a propósito.

Éste hace dos cosas por separado: encuentra las llamadas, y después clasifica
cada una con core/clasificador.py. Los umbrales salen medidos sobre las
anotaciones de la cátedra, no elegidos a ojo — ver analisis/calibrar.py.

Cómo barre el audio
-------------------
Por bloques, como hacía strong_detector, y por el mismo motivo: el fondo se
estima con la mediana temporal de cada bin, así que conviene recalcularlo
cada tanto para que el detector se adapte si el ruido cambia a lo largo del
registro. Además el espectrograma a hop 128 ocupa mucho: un audio de dos
minutos a 250 kHz da 234.000 frames, y tenerlo entero en memoria son cientos
de megas.
"""
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Tuple

import numpy as np

from core.clasificador import DUDOSA, FLAT_GOL, Resultado, clasificar
from core.descriptores import HOP, Analizador, Descriptores
from core.parametros import CALIBRADOS, Parametros
from core.revision import en_zona_ruido


# Los umbrales están en core/parametros.py, con la medición que justifica
# cada uno. Se reciben por `par` para poder moverlos desde el programa.

# Separación mínima entre dos llamadas para contarlas distintas.
SEPARACION_MS = 15.0

# Ancho de cada zona de frecuencia del umbral adaptativo. Cada zona tiene su
# propio umbral porque el ruido no se comporta igual en todo el rango: abajo
# de 40 kHz tiene picos mucho más altos que entre 45 y 65.
ZONA_HZ = 5_000.0


@dataclass
class Vocalizacion:
    """Una vocalización encontrada y clasificada."""
    inicio_s: float
    fin_s: float
    tipo: str                       # 'Flat', 'FM', 'harmonic', 'Flat Gol' o 'dudosa'
    f0_khz: float
    fmin_hz: float
    fmax_hz: float
    snr_db: float
    motivo: str = ''                # por qué se la clasificó así
    descriptores: Optional[Descriptores] = field(default=None, repr=False)

    @property
    def duracion_ms(self) -> float:
        return (self.fin_s - self.inicio_s) * 1000.0

    # Los widgets del programa dibujan eventos leyendo `start_s` y `end_s`,
    # que son los nombres que usan USVEvent y StrongEvent. Con estos alias una
    # Vocalizacion se dibuja con el mismo código, sin tocar los widgets.
    @property
    def start_s(self) -> float:
        return self.inicio_s

    @property
    def end_s(self) -> float:
        return self.fin_s

    @property
    def peak_energy(self) -> float:
        return self.snr_db

    def desplazada(self, dt: float) -> 'Vocalizacion':
        """Copia con los tiempos corridos, para dibujar sobre un recorte."""
        return replace(self, inicio_s=self.inicio_s + dt, fin_s=self.fin_s + dt)


class DetectorTipos:
    """
    Encuentra las vocalizaciones de un audio y les asigna tipo.

    Parámetros
    ----------
    par
        Los umbrales con los que trabajar; por defecto, los calibrados. Ver
        core/parametros.py.
    bloque_s
        Cuánto audio se procesa por vez.
    """

    def __init__(self, par: Parametros = CALIBRADOS, bloque_s: float = 20.0):
        self.par = par
        self.bloque_s = bloque_s
        # Los umbrales por zona de la última detección adaptativa, para poder
        # mostrarlos o revisarlos. None si se usó el umbral fijo.
        self.umbrales_zona: Optional[np.ndarray] = None

    # ── API ─────────────────────────────────────────────────────────────────

    def detectar(self, muestras: np.ndarray, sr: int,
                 progress_cb: Optional[Callable[[int], None]] = None,
                 abort_cb: Optional[Callable[[], bool]] = None
                 ) -> List[Vocalizacion]:
        y = np.asarray(muestras, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)

        if self.par.f0_min_hz >= sr / 2.0 or len(y) < 4096:
            return []

        # El espectrograma de cada bloque se calcula una sola vez y se reusa
        # en las tres pasadas del umbral adaptativo (la primera, la medición
        # del ruido y la segunda): las tres lo pedían con los mismos datos y
        # el Analizador no se modifica después de armarlo. Era el 75% del
        # tiempo. Se descarta al terminar, para no retener memoria.
        self._cache_bloques = {}
        try:
            encontradas = self._detectar(y, sr, progress_cb, abort_cb)
        finally:
            self._cache_bloques = {}

        # Modo limpio: fuera las dudosas débiles de la zona de ruido. Se
        # filtra recién al final, y no al clasificar, para que la medición
        # del ruido del umbral adaptativo sea la misma en los dos modos.
        minimo = self.par.zona_ruido_min_db
        if minimo > 0:
            encontradas = [v for v in encontradas
                           if not (v.tipo == DUDOSA and en_zona_ruido(v.f0_khz)
                                   and v.snr_db < minimo)]
        return encontradas

    def _detectar(self, y, sr, progress_cb, abort_cb) -> List[Vocalizacion]:
        k = self.par.umbral_desvios
        adaptativo = np.isfinite(k) and k > 0
        if not adaptativo:
            return self._barrer(y, sr, None, progress_cb, abort_cb, 0, 100)

        # Umbral adaptativo por audio: una primera pasada con el umbral fijo
        # encuentra las vocalizaciones obvias, se mide el ruido del audio sin
        # ellas, y la segunda pasada busca con el umbral de cada zona. Ver
        # umbral_desvios en core/parametros.py.
        obvias = self._barrer(y, sr, None, progress_cb, abort_cb, 0, 45)
        if abort_cb and abort_cb():
            return []
        self.umbrales_zona = self._umbrales_por_zona(y, sr, obvias, abort_cb)
        if self.umbrales_zona is None:
            return []
        if progress_cb:
            progress_cb(55)
        return self._barrer(y, sr, self.umbrales_zona, progress_cb, abort_cb,
                            55, 100)

    # ── Interno ─────────────────────────────────────────────────────────────

    def _analizador(self, y: np.ndarray, sr: int, ini: int, fin: int) -> Analizador:
        """El Analizador del bloque [ini, fin), calculado una sola vez por audio."""
        cache = getattr(self, '_cache_bloques', None)
        if cache is None:
            return Analizador(y[ini:fin], sr, ini / float(sr), par=self.par)
        if (ini, fin) not in cache:
            cache[(ini, fin)] = Analizador(y[ini:fin], sr, ini / float(sr),
                                           par=self.par)
        return cache[(ini, fin)]

    def _bloques(self, total: int, sr: int):
        """(inicio con solape, fin, inicio sin solape) de cada bloque."""
        bloque = max(int(self.bloque_s * sr), 1 << 16)
        # Solape para no partir al medio una llamada que caiga justo en el
        # corte; después se deduplica.
        solape = int(0.3 * sr)
        pos = 0
        while pos < total:
            fin = min(pos + bloque, total)
            yield max(0, pos - solape), fin, pos
            pos = fin

    def _barrer(self, y: np.ndarray, sr: int,
                umbrales: Optional[np.ndarray],
                progress_cb, abort_cb, p0: int, p1: int) -> List[Vocalizacion]:
        """Recorre el audio por bloques con el umbral fijo (`umbrales` None)
        o con uno por zona de frecuencia."""
        encontradas: List[Vocalizacion] = []
        total = len(y)
        for ini, fin, _ in self._bloques(total, sr):
            if abort_cb and abort_cb():
                return []
            an = self._analizador(y, sr, ini, fin) if fin - ini >= 4096 else None
            encontradas.extend(self._detectar_bloque(
                y[ini:fin], sr, ini / float(sr), umbrales, an=an))
            if progress_cb:
                progress_cb(min(99, p0 + int((p1 - p0) * fin / total)))

        encontradas = self._deduplicar(encontradas)
        encontradas.sort(key=lambda v: v.inicio_s)
        encontradas = self._fusionar(encontradas, self.par.fusion_ms)
        if progress_cb and p1 >= 100:
            progress_cb(100)
        return encontradas

    def _zonas(self, f_banda: np.ndarray) -> Tuple[np.ndarray, int]:
        """A qué zona de ZONA_HZ pertenece cada fila de la banda, y cuántas
        zonas hay."""
        lo, hi = self.par.banda_f0
        bordes = np.arange(lo, hi + ZONA_HZ, ZONA_HZ)
        n = len(bordes) - 1
        return np.clip(np.digitize(f_banda, bordes) - 1, 0, n - 1), n

    def _umbrales_por_zona(self, y: np.ndarray, sr: int,
                           obvias: List[Vocalizacion],
                           abort_cb=None) -> Optional[np.ndarray]:
        """
        El umbral de cada zona de frecuencia para este audio.

        Para cada zona se toma, en cada instante, el punto más fuerte de esa
        zona: eso es lo que el detector compara contra el umbral. Se juntan
        todos los instantes del audio **salvo los de las vocalizaciones** (con
        un margen a cada lado), para que la propia llamada no infle la cuenta,
        y el umbral es la media de esos picos más `umbral_desvios` veces su
        desviación estándar.
        """
        par = self.par
        margen = 0.05
        picos = None
        for ini, fin, pos in self._bloques(len(y), sr):
            if abort_cb and abort_cb():
                return None
            if fin - ini < 4096:
                continue
            an = self._analizador(y, sr, ini, fin)
            zona, n = self._zonas(an._f_banda)
            if picos is None:
                picos = [[] for _ in range(n)]
            # Sin contar dos veces el solape entre bloques.
            libre = an.t >= pos / float(sr)
            for v in obvias:
                libre &= ~((an.t >= v.inicio_s - margen) &
                           (an.t <= v.fin_s + margen))
            for k in range(n):
                filas = zona == k
                if filas.any() and libre.any():
                    picos[k].append(an._r_banda[filas][:, libre].max(axis=0))
        if picos is None:
            return None

        umbrales = np.empty(len(picos))
        for k, partes in enumerate(picos):
            if not partes:
                umbrales[k] = par.snr_min_db
                continue
            x = np.concatenate(partes)
            umbrales[k] = x.mean() + par.umbral_desvios * x.std()
        return umbrales

    def _detectar_bloque(self, y: np.ndarray, sr: int, t0: float,
                         umbrales: Optional[np.ndarray] = None,
                         an: Optional[Analizador] = None
                         ) -> List[Vocalizacion]:
        if len(y) < 4096:
            return []

        par = self.par
        if an is None:
            an = Analizador(y, sr, t0, par=par)
        snr, f_pico, conc, broad, ruido_bajo = an.perfil()

        if umbrales is None:
            supera = snr >= par.snr_min_db
            umbral_fila = None
        else:
            # Cada fila de la banda se compara contra el umbral de su zona, y
            # en cada instante se queda la que más lo supera.
            zona, _ = self._zonas(an._f_banda)
            umbral_fila = umbrales[zona]
            snr, f_pico, conc, supera, pico = self._perfil_zonas(an, umbral_fila)

        # El veto por ruido grave sólo se aplica a los frames cuya
        # fundamental cae cerca de ese ruido: ver ruido_bajo_f0_hz.
        veto_bajo = ((ruido_bajo > par.ruido_bajo_max) &
                     (f_pico < par.ruido_bajo_f0_hz))
        bueno = (supera & (conc >= par.conc_min) &
                 (broad <= par.broad_max) & ~veto_bajo)

        dt = HOP / float(sr)
        min_frames = max(2, int(par.min_duracion_ms / 1000.0 / dt))
        hueco = max(1, int(SEPARACION_MS / 1000.0 / dt))

        rescate = np.isfinite(par.rescate_z_min)
        if rescate:
            med_ruido, mad_ruido = self._ruido_local(snr, dt, par.ventana_ruido_s)

        salida: List[Vocalizacion] = []
        for i0, i1 in self._tramos(bueno, f_pico, hueco):
            corto = i1 - i0 + 1 < min_frames
            if corto and not rescate:
                continue
            # Se mide y se clasifica con el mismo camino que usa la
            # calibración: contorno() vuelve a aislar la llamada alrededor del
            # centro, la extiende y le busca el armónico. Con umbral por zona,
            # el contorno se busca con el umbral de la zona donde está.
            snr_min = (None if umbral_fila is None else
                       float(umbral_fila[pico[i0:i1 + 1]].min()))
            v = self._armar(an, dt, i0, i1, float(an.t[(i0 + i1) // 2]),
                            snr_min=snr_min)
            if v is None:
                continue
            if corto:
                # Tramo fuerte corto: sólo entra si, ya estirado, se comporta
                # como una llamada. Ver rescate_z_min en core/parametros.py.
                c = (i0 + i1) // 2
                z = (float(snr[i0:i1 + 1].max()) - med_ruido[c]) / mad_ruido[c]
                d = v.descriptores
                # Sin armónico también entra si es una Flat Gol: larga y
                # clara. Pedirle armónico dejaba afuera justo a esas.
                if (z < par.rescate_z_min or
                        d.n_frames < par.rescate_min_frames or
                        (d.frac_armonico < par.rescate_frac_armonico and
                         v.tipo != FLAT_GOL)):
                    continue
                v = replace(v, motivo=f'{v.motivo}; rescatada: tramo fuerte '
                                      f'corto, {z:.1f} desvíos sobre el ruido local')
            salida.append(v)

        salida.extend(self._por_armonico(an, bueno, broad, dt, min_frames,
                                         hueco, salida))
        return salida

    def _por_armonico(self, an: Analizador, bueno: np.ndarray,
                      broad: np.ndarray, dt: float, min_frames: int,
                      hueco: int,
                      ya: List[Vocalizacion]) -> List[Vocalizacion]:
        """
        Segundo pase: llamadas que se ven por el armónico y no por la
        fundamental.

        El primer pase sólo puede encontrar una llamada si su fundamental
        supera `snr_min_db`. En muchas vocalizaciones de estas grabaciones el
        armónico viene bastante más fuerte que la fundamental — medido, el
        pico mediano de las complex_harmonic cae en 89 kHz — y entonces lo más
        nítido del espectrograma queda invisible para el detector.

        Acá se entra al revés: un pico fuerte en la banda del armónico, que
        además tenga algo de energía en la mitad de su frecuencia. Lo segundo
        es lo que lo separa de un sonido suelto: un armónico sin fundamental
        no es un armónico.

        El pase es **aditivo**: sólo mira frames que el primero ya descartó y
        descarta lo que caiga sobre algo ya encontrado, así que no puede
        cambiar lo que el detector venía dando.
        """
        par = self.par
        if not np.isfinite(par.snr_entrada_arm_db):
            return []

        snr_arm, f_arm, snr_mitad = an.perfil_armonico()
        f0 = f_arm / 2.0
        lo, hi = par.banda_f0
        abre = ((snr_arm >= par.snr_entrada_arm_db) &
                (snr_mitad >= par.snr_f0_debil_db) &
                (f0 >= lo) & (f0 <= hi) &
                (broad <= par.broad_max) & ~bueno)
        if not abre.any():
            return []

        # La fundamental de estas llamadas está por debajo de snr_min_db, así
        # que el contorno hay que buscarlo con el umbral flojo o no encuentra
        # nada — es la misma razón por la que el primer pase no las ve.
        nuevas: List[Vocalizacion] = []
        for i0, i1 in self._tramos(abre, f0, hueco):
            if i1 - i0 + 1 < min_frames:
                continue
            ini, fin = float(an.t[i0]), float(an.t[i1] + dt)
            if any(v.inicio_s < fin and ini < v.fin_s for v in ya):
                continue
            v = self._armar(an, dt, i0, i1, float(an.t[(i0 + i1) // 2]),
                            snr_min=par.snr_f0_debil_db)
            if v is not None:
                nuevas.append(v)
        return nuevas

    def _armar(self, an: Analizador, dt: float, i0: int, i1: int,
               centro: float, snr_min: Optional[float] = None
               ) -> Optional[Vocalizacion]:
        """Mide el tramo, lo clasifica y arma la Vocalizacion."""
        par = self.par
        d = an.medir(centro) if snr_min is None else an.medir(centro,
                                                              snr_min=snr_min)
        if d is None:
            return None
        r: Optional[Resultado] = clasificar(d, par)
        if r is None:
            return None
        if d.duracion_ms < par.min_duracion_ms:
            return None

        medio = d.f0_mediana_khz * 1000.0
        return Vocalizacion(
            inicio_s=float(an.t[i0]),
            fin_s=float(an.t[i1] + dt),
            tipo=r.tipo,
            f0_khz=d.f0_mediana_khz,
            fmin_hz=medio - d.recorrido_khz * 500.0,
            fmax_hz=medio + d.recorrido_khz * 500.0,
            snr_db=d.snr_max_db,
            motivo=r.motivo,
            descriptores=d,
        )

    @staticmethod
    def _tramos(bueno: np.ndarray, f_pico: np.ndarray,
                hueco_max: int, salto_max_hz: float = 10_000.0):
        """
        Agrupa frames buenos en tramos continuos.

        Se corta cuando el pico pega un salto de frecuencia, no sólo cuando
        hay un hueco: dos llamadas seguidas a frecuencias distintas tienen que
        quedar separadas aunque no haya silencio entre ellas.
        """
        indices = np.where(bueno)[0]
        if len(indices) == 0:
            return

        i0 = anterior = indices[0]
        for j in indices[1:]:
            if j - anterior <= hueco_max and \
                    abs(f_pico[j] - f_pico[anterior]) <= salto_max_hz:
                anterior = j
            else:
                yield i0, anterior
                i0 = anterior = j
        yield i0, anterior

    @staticmethod
    def _perfil_zonas(an: Analizador, umbral_fila: np.ndarray):
        """
        Como Analizador.perfil(), pero eligiendo en cada instante la fila que
        más supera el umbral de su zona en vez de la más fuerte a secas: una
        llamada en una zona tranquila tiene que poder ganarle a un ruido algo
        más fuerte en una zona ruidosa.

        Devuelve (snr, f_pico, concentracion, supera_umbral, fila_pico).
        """
        R = an._r_banda
        exceso = R - umbral_fila[:, None]
        pico = exceso.argmax(axis=0)
        cols = np.arange(R.shape[1])
        snr = R[pico, cols]
        f_pico = an._f_banda[pico]
        supera = exceso[pico, cols] >= 0

        ex = np.clip(10.0 ** (R / 10.0) - 1.0, 0.0, None)
        total = ex.sum(axis=0)
        cerca_i = np.clip(pico[None, :] + np.arange(-4, 5)[:, None],
                          0, R.shape[0] - 1)
        cerca = np.take_along_axis(ex, cerca_i, axis=0).sum(axis=0)
        conc = np.where(total > 0, cerca / np.maximum(total, 1e-30), 0.0)
        return snr, f_pico, conc, supera, pico

    @staticmethod
    def _ruido_local(snr: np.ndarray, dt: float, ventana_s: float,
                     paso_s: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
        """
        Nivel típico (mediana) y cuánto salta (MAD) el pico de cada frame,
        mirando `ventana_s` segundos a cada lado.

        Se calcula cada `paso_s` y se interpola en el medio: el ruido no
        cambia en menos de un cuarto de segundo, y recalcular la mediana en
        cada uno de los decenas de miles de frames del bloque es mucho más
        lento sin cambiar el resultado. Por el mismo motivo se toma un frame
        de cada dos dentro de la ventana.

        La MAD se lleva a escala de desvío estándar (×1.4826) y se le pone un
        piso de 0.3 dB, para que un tramo de silencio perfecto no haga que
        cualquier cosa parezca enorme.
        """
        n = len(snr)
        medio = max(1, int(ventana_s / dt))
        paso = max(1, int(paso_s / dt))
        centros = np.arange(0, n, paso)
        med = np.empty(len(centros))
        mad = np.empty(len(centros))
        for j, c in enumerate(centros):
            tramo = snr[max(0, c - medio):c + medio + 1:2]
            m = float(np.median(tramo))
            med[j] = m
            mad[j] = float(np.median(np.abs(tramo - m))) * 1.4826
        x = np.arange(n)
        return (np.interp(x, centros, med),
                np.maximum(np.interp(x, centros, mad), 0.3))

    @staticmethod
    def _fusionar(vocs: List[Vocalizacion],
                  hueco_ms: float) -> List[Vocalizacion]:
        """
        Junta las llamadas partidas en dos. Ver fusion_ms en
        core/parametros.py.

        Se exige la misma fundamental (±1.5 kHz) además de la cercanía: dos
        llamadas distintas pegadas suelen estar a frecuencias distintas, y
        las dos mitades de una partida salen con la f0 idéntica porque se
        miden con el mismo contorno.
        """
        if hueco_ms <= 0 or not vocs:
            return vocs
        salida = [vocs[0]]
        for v in vocs[1:]:
            p = salida[-1]
            if (v.inicio_s - p.fin_s <= hueco_ms / 1000.0 and
                    abs(v.f0_khz - p.f0_khz) <= 1.5):
                # Se queda con la medición de la mitad más fuerte y con el
                # tramo completo de las dos.
                mejor = p if p.snr_db >= v.snr_db else v
                salida[-1] = replace(mejor, inicio_s=p.inicio_s,
                                     fin_s=max(p.fin_s, v.fin_s))
            else:
                salida.append(v)
        return salida

    @staticmethod
    def _deduplicar(vocs: List[Vocalizacion],
                    tol_s: float = 0.01) -> List[Vocalizacion]:
        """Quita las repetidas que produce el solape entre bloques."""
        salida: List[Vocalizacion] = []
        for v in sorted(vocs, key=lambda x: x.inicio_s):
            if salida and v.inicio_s - salida[-1].inicio_s < tol_s:
                if v.fin_s > salida[-1].fin_s:
                    salida[-1] = v
                continue
            salida.append(v)
        return salida
