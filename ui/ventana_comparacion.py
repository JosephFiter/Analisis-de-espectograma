"""
Resultado de comparar el detector contra la planilla.

Arriba los números, abajo el detalle fila por fila. La tabla es lo que hace
que la medición sirva para algo más que mirar un porcentaje: cada fila es una
vocalización concreta, y con doble clic el programa carga ese audio y salta a
ese instante para poder ver qué pasó.

Es una ventana suelta y no un diálogo, igual que las de video y espectrograma.
La diferencia no es cosmética: un diálogo no aparece en la barra de tareas, no
se puede mandar atrás de la ventana principal y se cierra con Escape. Esto se
queda abierto todo el rato que dure la revisión, mientras se usa el programa
para mirar cada error, así que tiene que comportarse como una ventana más.
"""
import os
from typing import Optional

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QComboBox, QGroupBox, QGridLayout,
    QAbstractItemView, QSplitter, QShortcut, QSpinBox,
)
from PyQt5.QtGui import QColor, QFont, QKeySequence
from PyQt5.QtCore import Qt, pyqtSignal

from core.clasificador import TIPOS, TIPOS_DETECTOR
from core.comparador import Resultado
from core import revision as rev
from core import modo
from ui import markers
from ui.vista_vocalizacion import VistaVocalizacion


# Un color por estado, para poder barrer la tabla con la vista.
_COLOR_ESTADO = {
    'correcta':        QColor(70, 140, 80),
    'tipo distinto':   QColor(200, 150, 40),
    'dudosa':          QColor(90, 170, 200),
    'no encontrada':   QColor(190, 70, 70),
    'falso positivo':  QColor(130, 110, 180),
}

# (título, ancho en píxeles). El ancho va fijo y no "ajustado al contenido":
# ese modo reparte el doble de lo necesario y empuja la última columna fuera
# de la ventana, con lo que aparece una barra de scroll horizontal aunque
# sobre lugar. 'Por qué' es la que estira y se queda con lo que reste.
_COLUMNAS = [
    ('Estado', 115), ('Sesión', 185), ('Momento', 80), ('Planilla', 90),
    ('Detector', 90), ('Revisión', 125), ('Duración', 120), ('f0', 85),
    ('SNR', 75), ('Por qué', 0), ('Fila Excel', 80),
]
_TITULOS = [c for c, _ in _COLUMNAS]
_COL_ESTIRA = _TITULOS.index('Por qué')
_COL_REVISION = _TITULOS.index('Revisión')

# Cómo se ve cada veredicto en la tabla.
_TEXTO_VEREDICTO = {
    rev.ES_LLAMADA: ('✓ es llamada', QColor(90, 196, 122)),
    rev.ES_RUIDO: ('✗ es ruido', QColor(224, 122, 122)),
    rev.TIPO_INCORRECTO: ('⇄ tipo incorrecto', QColor(120, 170, 235)),
    rev.NO_SE: ('? no sé', QColor(232, 168, 90)),
}
_TEXTO_ZONA = ('⚠ zona de ruido', QColor(200, 170, 60))

# Filtro de revisión: (texto, condición sobre (veredicto, en_zona)).
_FILTROS_REVISION = [
    ('Todas', lambda v, z: True),
    ('En zona de ruido', lambda v, z: z),
    ('Zona de ruido sin revisar', lambda v, z: z and not v),
    ('Ya revisadas', lambda v, z: bool(v)),
    ('Marcadas: es llamada', lambda v, z: v == rev.ES_LLAMADA),
    ('Marcadas: es ruido', lambda v, z: v == rev.ES_RUIDO),
    ('Marcadas: tipo incorrecto', lambda v, z: v == rev.TIPO_INCORRECTO),
    ('Marcadas: no sé', lambda v, z: v == rev.NO_SE),
]


# Cómo se ofrece en los filtros "no hay nada de ese lado".
_NINGUNO_PLANILLA = '(no está en la planilla)'
_NINGUNO_DETECTOR = '(no la encontró)'


def _mmss(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f'{int(m)}:{s:05.2f}'


def _texto_duracion(c) -> str:
    """La duración medida; si el detector no la encontró, la de la planilla,
    aclarado, porque es la que usa el filtro de duración."""
    if c.duracion_ms:
        return f'{c.duracion_ms:.1f} ms'
    d = c.duracion_planilla_ms
    if d is not None and d == d:
        return f'{d:.0f} ms (planilla)'
    return '—'


class VentanaComparacion(QWidget):
    """Muestra un Resultado y deja navegar los errores."""

    ir_a = pyqtSignal(str, float, str)  # (ruta del audio, instante en segundos, sesión)
    closed = pyqtSignal()

    def __init__(self, resultado: Resultado, rutas: dict, parent=None):
        # Sin padre y con Qt.Window: es el mismo patrón que usan las ventanas
        # de video y de espectrograma del programa, y es lo que la hace una
        # ventana independiente de verdad — con su lugar en la barra de
        # tareas, y que se puede mandar atrás de la principal.
        super().__init__(None, Qt.Window)
        self.setWindowTitle('Comparación contra la planilla — '
                            + modo.DESCRIPCION[modo.actual()] + ' — '
                            + resultado.resumen())
        self.resize(1180, 780)
        self.setMinimumSize(760, 480)
        self._res = resultado
        self._rutas = rutas            # sesion.id -> ruta del wav
        self._filas = []               # Caso de cada fila visible
        self._vista = None             # ventanita con el espectrograma
        self._revision = rev.Revision()    # marcas hechas a mano, del Excel

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        lay.addWidget(self._panel_numeros())

        # Los números y la matriz van arriba y la tabla abajo, separados por
        # un divisor: en una revisión larga conviene poder achicar el resumen
        # y darle toda la ventana a la lista de errores.
        self._split = QSplitter(Qt.Vertical)
        self._split.addWidget(self._panel_matriz())
        abajo = QWidget()
        vl = QVBoxLayout(abajo)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)
        vl.addLayout(self._fila_filtros())
        vl.addLayout(self._fila_revision())
        vl.addWidget(self._tabla(), 1)
        self._split.addWidget(abajo)
        self._split.setStretchFactor(0, 0)
        self._split.setStretchFactor(1, 1)
        self._split.setCollapsible(0, True)
        lay.addWidget(self._split, 1)

        lay.addLayout(self._fila_botones())
        self._aplicar_filtro()

    def closeEvent(self, event):
        if self._revision.pendiente:
            try:
                self._revision.guardar()
            except OSError:
                pass    # ya se avisó en la barra al marcar; no se puede más
        if self._vista is not None:
            self._vista.close()
        self.closed.emit()
        event.accept()

    # ── Números ─────────────────────────────────────────────────────────────

    def _panel_numeros(self) -> QGroupBox:
        r = self._res
        g = QGroupBox('Resultado')
        lay = QHBoxLayout(g)
        lay.setSpacing(18)

        def bloque(valor: str, etiqueta: str, detalle: str, color: str):
            caja = QVBoxLayout()
            v = QLabel(valor)
            f = QFont(); f.setPointSize(26); f.setBold(True)
            v.setFont(f)
            v.setStyleSheet(f'color:{color};')
            v.setAlignment(Qt.AlignCenter)
            caja.addWidget(v)
            e = QLabel(etiqueta)
            e.setAlignment(Qt.AlignCenter)
            e.setStyleSheet('font-weight:bold;')
            caja.addWidget(e)
            d = QLabel(detalle)
            d.setAlignment(Qt.AlignCenter)
            d.setStyleSheet('color:#999; font-size:11px;')
            caja.addWidget(d)
            lay.addLayout(caja)

        bloque(f'{r.acierto_total:.0f}%', 'encuentra y clasifica bien',
               f'{r.correctas} de {r.anotadas} anotadas', '#5ac47a')
        bloque(f'{r.recall:.0f}%', 'las encuentra',
               f'{r.encontradas} de {r.anotadas}', '#7fb0e0')
        bloque(f'{r.acierto_de_tipo:.0f}%', 'tipo correcto',
               f'{r.correctas} de {r.encontradas} encontradas', '#b89cf0')
        bloque(f'{r.tipo_distinto}', 'tipo distinto',
               'la planilla dice otro tipo', '#c89628')
        segun = r.dudosas_segun_planilla()
        bloque(f'{r.dudosas}', 'dudosas',
               'planilla: ' + (', '.join(f'{n} {t}' for t, n in segun.items())
                               or '—'),
               '#5aaac8')
        bloque(f'{r.precision:.0f}%', 'de lo que reporta es real',
               f'{r.encontradas} de {r.detecciones} detecciones', '#e8a85a')
        bloque(f'{r.falsos_positivos}', 'falsos positivos',
               'reportadas de más', '#e07a7a')
        return g

    def _panel_matriz(self) -> QGroupBox:
        r = self._res
        g = QGroupBox('Por tipo  —  filas: lo que dice la planilla, '
                      'columnas: lo que dijo el detector')
        grid = QGridLayout(g)
        grid.setSpacing(4)

        cols = list(TIPOS_DETECTOR) + ['no encontrada']
        for j, c in enumerate(cols):
            lbl = QLabel(c)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet('font-weight:bold;')
            grid.addWidget(lbl, 0, j + 1)

        matriz = r.matriz()
        for i, t in enumerate(TIPOS):
            n = sum(matriz[t].values())
            enc = QLabel(f'{t}  (n={n})')
            enc.setStyleSheet(
                f'font-weight:bold; color:{markers.color_vocalizacion(t).name()};')
            grid.addWidget(enc, i + 1, 0)
            for j, c in enumerate(cols):
                v = matriz[t][c]
                pct = 100.0 * v / n if n else 0.0
                celda = QLabel(f'{v}   ({pct:.0f}%)' if n else '—')
                celda.setAlignment(Qt.AlignCenter)
                acierto = (c == t)
                celda.setStyleSheet(
                    'padding:4px; border-radius:3px;' +
                    ('background:#2e5c3a; font-weight:bold;' if acierto and v
                     else 'background:#3a3a44;' if v else 'color:#666;'))
                grid.addWidget(celda, i + 1, j + 1)

        aviso = QLabel(
            'Flat Gol: en la planilla, toda Flat que dura 30 ms o más. '
            'Dudosa es un tipo del detector que la planilla no tiene: su '
            'columna muestra qué dice la planilla de esas llamadas. '
            'Flat y FM tienen muy pocos ejemplos anotados: cada acierto mueve '
            'su porcentaje más de diez puntos.')
        aviso.setWordWrap(True)
        aviso.setStyleSheet('color:#999; font-size:11px;')
        grid.addWidget(aviso, len(TIPOS) + 1, 0, 1, len(cols) + 1)
        return g

    # ── Filtros y tabla ─────────────────────────────────────────────────────

    def _fila_filtros(self) -> QHBoxLayout:
        fila = QHBoxLayout()
        fila.addWidget(QLabel('Mostrar:'))
        self._filtro = QComboBox()
        self._filtro.addItems(['Sólo los errores', 'Todo',
                               'No encontradas', 'Tipo distinto',
                               'Dudosas', 'Falsos positivos', 'Correctas'])
        self._filtro.currentIndexChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro)

        fila.addWidget(QLabel('   Sesión:'))
        self._filtro_sesion = QComboBox()
        self._filtro_sesion.addItem('Todas')
        self._filtro_sesion.addItems(self._res.sesiones)
        self._filtro_sesion.currentIndexChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro_sesion)

        # Por tipo, de los dos lados: lo que dice la planilla y lo que dijo el
        # detector. Juntos dejan ir directo a una celda de la matriz, por
        # ejemplo "planilla Flat Gol, detector FM".
        fila.addWidget(QLabel('   Planilla:'))
        self._filtro_planilla = QComboBox()
        self._filtro_planilla.addItems(['Todas'] + list(TIPOS) + [_NINGUNO_PLANILLA])
        self._filtro_planilla.currentIndexChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro_planilla)

        fila.addWidget(QLabel('   Detector:'))
        self._filtro_detector = QComboBox()
        self._filtro_detector.addItems(['Todos'] + list(TIPOS_DETECTOR) + [_NINGUNO_DETECTOR])
        self._filtro_detector.currentIndexChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro_detector)

        fila.addWidget(QLabel('   Revisión:'))
        self._filtro_revision = QComboBox()
        self._filtro_revision.addItems([t for t, _ in _FILTROS_REVISION])
        self._filtro_revision.currentIndexChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro_revision)

        # Duración mínima. Usa la medida por el detector; en las que no
        # encontró, la que anotó la planilla (ver Caso.duracion_para_filtrar).
        fila.addWidget(QLabel('   Dura más de:'))
        self._filtro_duracion = QSpinBox()
        self._filtro_duracion.setRange(0, 1000)
        self._filtro_duracion.setSingleStep(5)
        self._filtro_duracion.setSuffix(' ms')
        self._filtro_duracion.setSpecialValueText('sin filtro')   # el 0
        self._filtro_duracion.setToolTip(
            'Muestra sólo las vocalizaciones que duran más que esto. Se usa la '
            'duración medida por el detector; en las que no encontró, la que '
            'anotó la planilla. 0 = sin filtro.')
        self._filtro_duracion.valueChanged.connect(self._aplicar_filtro)
        fila.addWidget(self._filtro_duracion)

        fila.addStretch()
        self._cuenta = QLabel('')
        self._cuenta.setStyleSheet('color:#999;')
        fila.addWidget(self._cuenta)
        return fila

    def _fila_revision(self) -> QHBoxLayout:
        """
        Botones para marcar a mano si una detección es llamada o ruido.

        Al marcar se pasa sola a la fila siguiente: la idea es recorrer una
        lista larga mirando la ventanita del espectrograma y apretando una
        tecla por fila. Las marcas se guardan en el Excel en cada clic, para
        no perder nada si el programa se cierra.
        """
        fila = QHBoxLayout()
        titulo = QLabel('Marcar la fila elegida:')
        titulo.setStyleSheet('font-weight:bold;')
        fila.addWidget(titulo)

        botones = [
            (f'✓ {rev.ES_LLAMADA}  (L)', rev.ES_LLAMADA, 'L', '#2e5c3a'),
            (f'✗ {rev.ES_RUIDO}  (R)', rev.ES_RUIDO, 'R', '#6a2e2e'),
            # Es llamada, pero el detector le puso mal el tipo.
            (f'⇄ {rev.TIPO_INCORRECTO}  (T)', rev.TIPO_INCORRECTO, 'T', '#2e4a6a'),
            (f'? {rev.NO_SE}  (N)', rev.NO_SE, 'N', '#6a5a2e'),
            ('Borrar marca  (Supr)', '', 'Delete', '#3a3a44'),
        ]
        for texto, veredicto, tecla, fondo in botones:
            b = QPushButton(texto)
            b.setStyleSheet(f'background:{fondo}; padding:4px 10px;')
            b.clicked.connect(lambda _, v=veredicto: self._marcar(v))
            fila.addWidget(b)
            # El atajo vale en toda la ventana, también con la tabla enfocada.
            atajo = QShortcut(QKeySequence(tecla), self)
            atajo.setContext(Qt.WindowShortcut)
            atajo.activated.connect(lambda v=veredicto: self._marcar(v))

        fila.addStretch()
        self._estado_revision = QLabel('')
        self._estado_revision.setStyleSheet('color:#999;')
        fila.addWidget(self._estado_revision)
        self._actualizar_estado_revision()
        return fila

    def _actualizar_estado_revision(self, error: str = ''):
        if error:
            self._estado_revision.setText(error)
            self._estado_revision.setStyleSheet('color:#e07a7a;')
            return
        if self._revision.error_lectura:
            self._estado_revision.setText(
                'No se pudo leer el Excel de revisión: '
                f'{self._revision.error_lectura}')
            self._estado_revision.setStyleSheet('color:#e07a7a;')
            return
        self._estado_revision.setText(
            f'{self._revision.total()} marcadas · se guardan en '
            f'registros/{os.path.basename(self._revision.archivo)}')
        self._estado_revision.setStyleSheet('color:#999;')

    def _tabla(self) -> QTableWidget:
        self._tab = QTableWidget(0, len(_COLUMNAS))
        self._tab.setHorizontalHeaderLabels(_TITULOS)
        self._tab.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tab.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tab.setAlternatingRowColors(True)
        self._tab.setWordWrap(False)
        self._tab.verticalHeader().setVisible(False)
        self._tab.verticalHeader().setDefaultSectionSize(24)
        # Un clic muestra el espectrograma de esa vocalización; el doble clic
        # además carga el audio en el programa. Son dos cosas distintas: ver
        # qué pasó es lo que se hace treinta veces seguidas, y cargar el audio
        # sólo cuando se quiere trabajar sobre él.
        self._tab.itemSelectionChanged.connect(self._mostrar_fila)
        self._tab.doubleClicked.connect(self._abrir_fila)

        cab = self._tab.horizontalHeader()
        for i, (_, ancho) in enumerate(_COLUMNAS):
            if i == _COL_ESTIRA:
                cab.setSectionResizeMode(i, QHeaderView.Stretch)
            else:
                cab.setSectionResizeMode(i, QHeaderView.Interactive)
                self._tab.setColumnWidth(i, ancho)
        cab.setStretchLastSection(False)
        return self._tab

    def _aplicar_filtro(self):
        quiere = self._filtro.currentText()
        sesion = self._filtro_sesion.currentText()
        en_planilla = self._filtro_planilla.currentText()
        en_detector = self._filtro_detector.currentText()
        cond_revision = _FILTROS_REVISION[self._filtro_revision.currentIndex()][1]
        dura_mas_de = self._filtro_duracion.value()

        def pasa(c):
            if sesion != 'Todas' and c.sesion != sesion:
                return False
            if dura_mas_de > 0:
                dur = c.duracion_para_filtrar
                if dur is None or dur <= dura_mas_de:
                    return False
            if not cond_revision(self._revision.veredicto(c.sesion, c.t_s),
                                 self._en_zona(c)):
                return False
            if en_planilla != 'Todas' and \
                    (c.tipo_planilla or _NINGUNO_PLANILLA) != en_planilla:
                return False
            if en_detector != 'Todos' and \
                    (c.tipo_detectado or _NINGUNO_DETECTOR) != en_detector:
                return False
            if quiere == 'Todo':
                return True
            if quiere == 'Sólo los errores':
                return c.es_error
            if quiere == 'Dudosas':
                return c.tipo_detectado == 'dudosa'
            return c.estado == {
                'No encontradas': 'no encontrada',
                'Tipo distinto': 'tipo distinto',
                'Falsos positivos': 'falso positivo',
                'Correctas': 'correcta',
            }[quiere]

        self._filas = [c for c in self._res.casos if pasa(c)]
        self._tab.setRowCount(len(self._filas))
        for f, c in enumerate(self._filas):
            valores = [
                c.estado, c.sesion, _mmss(c.t_s),
                c.tipo_planilla or '—', c.tipo_detectado or '—',
                '',     # Revisión: lo completa _pintar_revision
                _texto_duracion(c),
                f'{c.f0_khz:.1f} kHz' if c.f0_khz else '—',
                f'{c.snr_db:.1f} dB' if c.snr_db else '—',
                c.motivo or '—',
                str(c.fila_excel) if c.fila_excel else '—',
            ]
            for col, v in enumerate(valores):
                it = QTableWidgetItem(v)
                if col == 0:
                    it.setForeground(_COLOR_ESTADO.get(c.estado, QColor('#ccc')))
                if col == _COL_ESTIRA:
                    # El motivo completo, por si no entra en la columna.
                    it.setToolTip(v)
                self._tab.setItem(f, col, it)
            self._pintar_revision(f)

        self._cuenta.setText(
            f'{len(self._filas)} fila(s)  ·  clic para ver el espectrograma, '
            'doble clic para abrirla en las ventanas del programa, con tus ajustes')
        self._cuenta.setStyleSheet('color:#999;')

    # ── Revisión ────────────────────────────────────────────────────────────

    @staticmethod
    def _en_zona(c) -> bool:
        """Sólo cuenta lo que detectó el detector: una no encontrada no tiene f0."""
        return bool(c.tipo_detectado and c.f0_khz and rev.en_zona_ruido(c.f0_khz))

    def _pintar_revision(self, fila: int):
        c = self._filas[fila]
        v = self._revision.veredicto(c.sesion, c.t_s)
        if v:
            texto, color = _TEXTO_VEREDICTO.get(v, (v, QColor('#ccc')))
        elif self._en_zona(c):
            texto, color = _TEXTO_ZONA
        else:
            texto, color = '', QColor('#ccc')
        it = QTableWidgetItem(texto)
        it.setForeground(color)
        if self._en_zona(c):
            zonas = ' y '.join(f'{lo:g}-{hi:g}' for lo, hi in rev.ZONAS_RUIDO_KHZ)
            it.setToolTip(f'La frecuencia cae en una franja de ruido ({zonas} kHz): '
                          'conviene mirarla antes de darla por buena.')
        self._tab.setItem(fila, _COL_REVISION, it)

    def _marcar(self, veredicto: str):
        """Marca la fila elegida, guarda el Excel y pasa a la siguiente."""
        fila = self._tab.currentRow()
        caso = self._caso_actual()
        if caso is None:
            self._actualizar_estado_revision('Elegí una fila primero.')
            return
        self._revision.marcar(caso, veredicto)
        try:
            self._revision.guardar()
            self._actualizar_estado_revision()
        except OSError:
            self._actualizar_estado_revision(
                'No se pudo guardar: el Excel de revisión está abierto en otro '
                'programa. Cerralo; la marca se guarda en la próxima.')
        self._pintar_revision(fila)
        # Se avanza aunque la fila ya no cumpla el filtro: la tabla se vuelve
        # a filtrar recién cuando se cambia un filtro, para no perder el lugar.
        if veredicto and fila + 1 < self._tab.rowCount():
            self._tab.selectRow(fila + 1)

    # ── Acciones ────────────────────────────────────────────────────────────

    def _caso_actual(self):
        fila = self._tab.currentRow()
        return self._filas[fila] if 0 <= fila < len(self._filas) else None

    def _mostrar_fila(self):
        """Dibuja la vocalización seleccionada en la ventanita de al lado."""
        caso = self._caso_actual()
        if caso is None:
            return
        ruta = self._rutas.get(caso.sesion)
        if not ruta or not os.path.isfile(ruta):
            return

        if self._vista is None:
            self._vista = VistaVocalizacion(self._res.parametros)
            self._vista.closed.connect(lambda: setattr(self, '_vista', None))
            # Al costado de esta ventana, para poder mirar las dos a la vez.
            g = self.geometry()
            self._vista.move(g.right() - self._vista.width(), g.bottom() + 10)
            self._vista.show()
        self._vista.mostrar(ruta, caso)

    def _abrir_fila(self):
        caso = self._caso_actual()
        if caso is None:
            return
        ruta = self._rutas.get(caso.sesion)
        if not ruta or not os.path.isfile(ruta):
            # El aviso va en la propia ventana y no en un cartel: los diálogos
            # modales abiertos desde acá se rompen en Windows.
            self._cuenta.setText(
                f'No se encontró el audio de la sesión {caso.sesion}')
            self._cuenta.setStyleSheet('color:#e07a7a;')
            return
        self.ir_a.emit(ruta, caso.t_s, caso.sesion)

    def _fila_botones(self) -> QHBoxLayout:
        fila = QHBoxLayout()
        cambios = self._res.parametros.difiere_de_calibrado()
        if cambios:
            texto = ', '.join(f'{k}: {b} → {a}' for k, (b, a) in cambios.items())
            aviso = QLabel(f'⚠  Umbrales cambiados respecto de los calibrados — {texto}')
            aviso.setStyleSheet('color:#e8a85a;')
            aviso.setWordWrap(True)
            fila.addWidget(aviso, 1)
        else:
            ok = QLabel('Corrido con los umbrales calibrados.')
            ok.setStyleSheet('color:#999;')
            fila.addWidget(ok, 1)

        exportar = QPushButton('Exportar CSV')
        exportar.setToolTip('Escribe el detalle completo en registros/, '
                            'con la fecha y hora en el nombre.')
        exportar.clicked.connect(self._exportar)
        fila.addWidget(exportar)

        cerrar = QPushButton('Cerrar')
        cerrar.clicked.connect(self.close)
        fila.addWidget(cerrar)
        return fila

    def _exportar(self):
        """
        Escribe el detalle completo en registros/, sin preguntar nada.

        No abre un selector de archivos a propósito: en Windows, abrir un
        diálogo modal desde una ventana suelta como ésta se rompe — los de la
        ventana principal andan bien porque se abren desde ella. Así que se
        escribe a una ruta fija y se avisa dónde quedó.
        """
        import csv
        from datetime import datetime

        carpeta = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', 'registros'))
        nombre = ('comparacion_'
                  + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
        destino = os.path.join(carpeta, nombre)

        try:
            os.makedirs(carpeta, exist_ok=True)
            with open(destino, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['estado', 'sesion', 'archivo', 'inicio_s',
                            'tipo_planilla', 'tipo_detectado', 'duracion_ms',
                            'f0_khz', 'snr_db', 'motivo', 'fila_excel'])
                for c in self._res.casos:
                    w.writerow([c.estado, c.sesion, c.archivo, f'{c.t_s:.4f}',
                                c.tipo_planilla or '', c.tipo_detectado or '',
                                f'{c.duracion_ms:.2f}', f'{c.f0_khz:.2f}',
                                f'{c.snr_db:.1f}', c.motivo, c.fila_excel or ''])
        except OSError as exc:
            self._cuenta.setText(f'No se pudo exportar: {exc}')
            self._cuenta.setStyleSheet('color:#e07a7a;')
            return

        self._cuenta.setText(
            f'✓ {len(self._res.casos)} filas en registros/{nombre}')
        self._cuenta.setStyleSheet('color:#7dca7d;')
