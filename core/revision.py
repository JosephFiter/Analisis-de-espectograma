"""
Revisión a mano de las detecciones: qué marcó una persona como llamada y qué
como ruido, guardado en un Excel.

Para qué
--------
Con el umbral adaptativo el detector encuentra más llamadas, pero también
reporta más cosas que no están en la planilla. Muchas caen en dos franjas
de frecuencia donde hay ruido de fondo (ver ZONAS_RUIDO_KHZ): ahí no se
descartan, se marcan para que alguien las mire. Lo que esa persona decide
queda en `registros/revision_detecciones.xlsx`, que se puede abrir con Excel
y llevar a la reunión.

El Excel es el registro: se lee al abrir la comparación y se reescribe
entero en cada marca. Si está abierto en Excel, Windows no deja escribirlo;
la marca queda en memoria y se guarda en la próxima que se pueda.

Cómo se reconoce una detección entre corridas
---------------------------------------------
Por sesión e instante. Si se cambian los umbrales el instante de una misma
detección se puede correr unos milisegundos, así que se busca con una
tolerancia de TOL_S y no por igualdad.
"""
import os
from datetime import datetime
from typing import Dict, List, Optional

# Franjas donde cae la fundamental del ruido de fondo, en kHz. Medido con la
# planilla del 2026-11-02 (364 anotadas) y el detector con umbral adaptativo
# de 4 desvíos: 333 encontradas, 199 falsos positivos.
#
#     fundamental      encontradas    falsos positivos
#     40-44 kHz          32 (10%)       117 (59%)
#     44-52 kHz         293 (88%)        55
#     64-66 kHz           0              15
#
# 40-44 es la línea ondulada de ~40 kHz que se ve en casi todas las
# grabaciones; 64-66 es otra franja donde no hay ni una llamada anotada.
# Las detecciones que caen acá no se descartan: se marcan para revisar.
ZONAS_RUIDO_KHZ = ((40.0, 44.0), (64.0, 66.0))

# Veredictos posibles, tal como se escriben en el Excel.
ES_LLAMADA = 'Es llamada'
ES_RUIDO = 'Es ruido'
# Es una llamada, pero el tipo que le puso el detector está mal.
TIPO_INCORRECTO = 'Tipo incorrecto'
NO_SE = 'No sé'
VEREDICTOS = (ES_LLAMADA, ES_RUIDO, TIPO_INCORRECTO, NO_SE)

TOL_S = 0.05

ARCHIVO = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'registros',
    'revision_detecciones.xlsx'))

COLUMNAS = ['Sesión', 'Archivo', 'Momento (m:ss)', 'Inicio (s)',
            'Estado en la comparación', 'Tipo en la planilla',
            'Tipo del detector', 'Frecuencia (kHz)', 'Fuerza (dB)',
            'Duración (ms)', 'Zona de ruido', 'Fila Excel', 'Veredicto',
            'Fecha de revisión']


def en_zona_ruido(f0_khz: float) -> bool:
    """¿La fundamental cae en una de las franjas de ruido?"""
    return any(lo <= f0_khz < hi for lo, hi in ZONAS_RUIDO_KHZ)


def mmss(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f'{int(m)}:{s:05.2f}'


class Revision:
    """Los veredictos, indexados por sesión, y su ida y vuelta al Excel."""

    def __init__(self, archivo: str = ARCHIVO):
        self.archivo = archivo
        self._filas: Dict[str, List[dict]] = {}   # sesión -> filas del Excel
        self.pendiente = False                    # hay marcas sin guardar
        self.error_lectura = ''
        self._cargar()

    # ── Consulta ────────────────────────────────────────────────────────────

    def _buscar(self, sesion: str, t_s: float) -> Optional[dict]:
        cerca = [f for f in self._filas.get(sesion, [])
                 if abs(f['Inicio (s)'] - t_s) <= TOL_S]
        return min(cerca, key=lambda f: abs(f['Inicio (s)'] - t_s)) if cerca else None

    def veredicto(self, sesion: str, t_s: float) -> str:
        f = self._buscar(sesion, t_s)
        return f['Veredicto'] if f else ''

    def total(self) -> int:
        return sum(len(v) for v in self._filas.values())

    # ── Cambios ─────────────────────────────────────────────────────────────

    def marcar(self, caso, veredicto: str) -> None:
        """Guarda (o borra, con veredicto '') la marca de un Caso."""
        fila = self._buscar(caso.sesion, caso.t_s)
        if not veredicto:
            if fila is not None:
                self._filas[caso.sesion].remove(fila)
            self.pendiente = True
            return
        datos = {
            'Sesión': caso.sesion,
            'Archivo': caso.archivo,
            'Momento (m:ss)': mmss(caso.t_s),
            'Inicio (s)': round(caso.t_s, 3),
            'Estado en la comparación': caso.estado,
            'Tipo en la planilla': caso.tipo_planilla or '',
            'Tipo del detector': caso.tipo_detectado or '',
            'Frecuencia (kHz)': round(caso.f0_khz, 1) if caso.f0_khz else '',
            'Fuerza (dB)': round(caso.snr_db, 1) if caso.snr_db else '',
            'Duración (ms)': round(caso.duracion_ms, 1) if caso.duracion_ms else '',
            'Zona de ruido': 'sí' if caso.f0_khz and en_zona_ruido(caso.f0_khz) else '',
            'Fila Excel': caso.fila_excel or '',
            'Veredicto': veredicto,
            'Fecha de revisión': datetime.now().strftime('%Y-%m-%d %H:%M'),
        }
        if fila is None:
            self._filas.setdefault(caso.sesion, []).append(datos)
        else:
            fila.update(datos)
        self.pendiente = True

    # ── Excel ───────────────────────────────────────────────────────────────

    def _cargar(self) -> None:
        if not os.path.isfile(self.archivo):
            return
        try:
            from openpyxl import load_workbook
            ws = load_workbook(self.archivo, read_only=True).active
            filas = ws.iter_rows(values_only=True)
            cab = list(next(filas, []) or [])
            for valores in filas:
                f = dict(zip(cab, valores))
                if not f.get('Sesión') or f.get('Inicio (s)') is None:
                    continue
                f['Inicio (s)'] = float(f['Inicio (s)'])
                self._filas.setdefault(f['Sesión'], []).append(f)
        except Exception as exc:     # archivo roto o de otro formato
            self.error_lectura = str(exc)

    def guardar(self) -> None:
        """Reescribe el Excel. Lanza OSError si está abierto en otro programa."""
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        ws = wb.active
        ws.title = 'Revisión'
        ws.append(COLUMNAS)
        todas = sorted((f for v in self._filas.values() for f in v),
                       key=lambda f: (f['Sesión'], f['Inicio (s)']))
        colores = {ES_LLAMADA: 'E2EFDA', ES_RUIDO: 'FCE4D6',
                   TIPO_INCORRECTO: 'DDEBF7', NO_SE: 'FFF2CC'}
        for f in todas:
            ws.append([f.get(c, '') for c in COLUMNAS])
            relleno = colores.get(f.get('Veredicto'))
            if relleno:
                ws.cell(ws.max_row, COLUMNAS.index('Veredicto') + 1).fill = \
                    PatternFill('solid', fgColor=relleno)
        for c in ws[1]:
            c.font = Font(name='Arial', bold=True, color='FFFFFF')
            c.fill = PatternFill('solid', fgColor='305496')
        for fila in ws.iter_rows(min_row=2):
            for c in fila:
                c.font = Font(name='Arial')
        anchos = [26, 24, 12, 10, 18, 16, 15, 12, 10, 12, 11, 9, 12, 16]
        for i, w in enumerate(anchos, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions

        os.makedirs(os.path.dirname(self.archivo), exist_ok=True)
        wb.save(self.archivo)     # PermissionError (OSError) si está abierto
        self.pendiente = False
