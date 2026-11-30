"""
Panel para mover los umbrales del detector sin tocar código.

Son los que mueven la aguja; el resto está en core/parametros.py con la
medición que los justifica. Cada control muestra entre paréntesis el valor
calibrado, para que siempre se vea de cuánto se está apartando.

El panel no aplica nada solo: entrega un `Parametros` cuando se lo piden. Así
el detector y la comparación usan exactamente lo mismo que está en pantalla.
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QDoubleSpinBox, QPushButton,
    QGridLayout,
)
from PyQt5.QtCore import pyqtSignal

from core.parametros import CALIBRADOS, Parametros


# (atributo, etiqueta, mínimo, máximo, paso, decimales, sufijo, ayuda)
_CONTROLES = [
    ('umbral_desvios', 'Umbral: desviaciones', 0.0, 20.0, 0.5, 1, '',
     'Umbral adaptativo: cuántas desviaciones estándar tiene que sobresalir\n'
     'una llamada sobre el ruido de ESE audio, medido sin contar las\n'
     'vocalizaciones y por zonas de frecuencia de 5 kHz.\n'
     'Más bajo encuentra más llamadas, y también más ruido.\n'
     '0 = usar el umbral fijo de "Energía mínima" (como antes).'),
    ('snr_min_db', 'Energía mínima', 5.0, 40.0, 1.0, 1, ' dB',
     'Umbral fijo: cuánto tiene que sobresalir la llamada sobre el ruido.\n'
     'Con el umbral adaptativo activo, se usa sólo en la primera pasada,\n'
     'la que encuentra las vocalizaciones obvias.'),
    ('conc_min', 'Concentración', 0.0, 1.0, 0.05, 2, '',
     'Cuán “tono puro” tiene que ser. Separa una vocalización de un golpe,\n'
     'que reparte su energía por todo el espectro.'),
    ('f0_min_hz', 'Banda: desde', 10_000.0, 90_000.0, 1_000.0, 0, ' Hz',
     'Piso de la banda donde se busca la fundamental.\n'
     'Bajarlo incluye las llamadas graves, y también la zona de ruido\n'
     'de 30-38 kHz que genera la mayoría de los falsos positivos.'),
    ('f0_max_hz', 'Banda: hasta', 20_000.0, 120_000.0, 1_000.0, 0, ' Hz',
     'Techo de la banda de búsqueda. Si se sube demasiado, el detector\n'
     'puede tomar el armónico por fundamental.'),
    ('min_duracion_ms', 'Duración mínima', 0.5, 60.0, 0.5, 1, ' ms',
     'Descarta lo más corto que esto: chasquidos y moteado del equipo.'),
    ('ruido_bajo_max', 'Ruido grave máx.', 0.0, 1.0, 0.05, 2, '',
     'Cuánta energía se tolera por debajo de 25 kHz: es el filtro de ruido\n'
     'mecánico. Sólo se aplica a las llamadas cuya fundamental cae cerca de\n'
     'ese ruido, porque una rata puede vocalizar mientras se mueve.'),
    ('corte_armonico', 'Corte de armónico', 0.0, 1.0, 0.05, 2, '',
     'En qué fracción de la llamada tiene que haber energía en el doble de\n'
     'su frecuencia para considerarla “harmonic”.'),
    ('control_arm_hasta_ms', 'Armónico: control', 0.0, 200.0, 10.0, 0, ' ms',
     'Hasta cuántos ms antes y después de la llamada se mira la banda del\n'
     'armónico. Si esa misma mancha aparece a los costados es el moteado\n'
     'de ~97 kHz y no cuenta como armónico. En 0 queda apagado.'),
    ('corte_recorrido_fm', 'Flat / FM', 0.1, 15.0, 0.1, 2, ' kHz',
     'Cuánto puede moverse el trazo y seguir contando como plano.\n'
     'Por encima de este valor se clasifica como FM.'),
    ('flat_gol_min_ms', 'Flat Gol: largo', 5.0, 200.0, 5.0, 0, ' ms',
     'Duración mínima de una Flat Gol: una Flat fuerte y larga, sin\n'
     'armónico. En la comparación, toda Flat de la planilla que dure esto\n'
     'o más cuenta como Flat Gol.'),
    ('flat_gol_snr_db', 'Flat Gol: fuerza', 5.0, 60.0, 1.0, 0, ' dB',
     'Cuánto tiene que sobresalir del ruido una Flat Gol.'),
    ('flat_gol_max_desvio_khz', 'Flat Gol: variación', 0.1, 5.0, 0.1, 2, ' kHz',
     'Cuánto puede moverse la frecuencia de una Flat Gol. Un poco más que\n'
     'una Flat común, pero no tanto como una FM.'),
    ('rescate_z_min', 'Rescate: desvíos', 0.0, 50.0, 0.5, 1, '',
     'Llamadas cuyo tramo fuerte es corto: se rescatan si sobresalen esta\n'
     'cantidad de desvíos sobre el ruido del segundo que las rodea (además\n'
     'de durar y tener armónico). Más bajo rescata más, y también más ruido.\n'
     'Muy alto (50) apaga el rescate.'),
    ('fusion_ms', 'Juntar partidas', 0.0, 200.0, 5.0, 0, ' ms',
     'Dos detecciones a menos de esto y con la misma frecuencia son una\n'
     'llamada partida en dos, y se cuentan como una. 0 lo apaga.'),
]


class ParametrosPanel(QWidget):
    """Los umbrales del detector, editables."""

    cambiado = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._spins = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        ayuda = QLabel(
            'Estos son los umbrales que usa el detector. Cambialos y volvé a '
            'validar para ver si mejora o empeora.')
        ayuda.setWordWrap(True)
        ayuda.setStyleSheet('color:#999; font-size:11px;')
        lay.addWidget(ayuda)

        grid = QGridLayout()
        grid.setSpacing(4)
        for fila, (attr, etiqueta, lo, hi, paso, dec, sufijo, tip) in enumerate(_CONTROLES):
            lbl = QLabel(etiqueta)
            lbl.setToolTip(tip)
            grid.addWidget(lbl, fila, 0)

            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(paso)
            spin.setDecimals(dec)
            spin.setSuffix(sufijo)
            spin.setValue(getattr(CALIBRADOS, attr))
            spin.setToolTip(tip)
            spin.valueChanged.connect(self._marcar)
            grid.addWidget(spin, fila, 1)
            self._spins[attr] = spin

            base = QLabel(f'({getattr(CALIBRADOS, attr):g})')
            base.setStyleSheet('color:#777; font-size:10px;')
            base.setToolTip('Valor calibrado')
            grid.addWidget(base, fila, 2)
        lay.addLayout(grid)

        fila_btn = QHBoxLayout()
        self._estado = QLabel('')
        self._estado.setStyleSheet('font-size:11px;')
        fila_btn.addWidget(self._estado, 1)
        restaurar = QPushButton('Restaurar calibrados')
        restaurar.setToolTip(
            'Vuelve a los valores con los que se midió el detector contra la '
            'planilla.')
        restaurar.clicked.connect(self.restaurar)
        fila_btn.addWidget(restaurar)
        lay.addLayout(fila_btn)

        self._marcar()

    # ── API ─────────────────────────────────────────────────────────────────

    def parametros(self) -> Parametros:
        """Los umbrales tal como están en pantalla."""
        valores = {a: s.value() for a, s in self._spins.items()}
        return CALIBRADOS.con(**valores)

    def set_parametros(self, par: Parametros):
        for attr, spin in self._spins.items():
            spin.blockSignals(True)
            spin.setValue(getattr(par, attr))
            spin.blockSignals(False)
        self._marcar()

    def restaurar(self):
        self.set_parametros(CALIBRADOS)
        self.cambiado.emit()

    # ── Interno ─────────────────────────────────────────────────────────────

    def _marcar(self):
        """Avisa si lo que hay en pantalla ya no es la configuración validada."""
        cambios = self.parametros().difiere_de_calibrado()
        if cambios:
            self._estado.setText(
                f'{len(cambios)} umbral(es) cambiado(s) — los resultados ya no '
                'son los validados')
            self._estado.setStyleSheet('color:#e8a85a; font-size:11px;')
        else:
            self._estado.setText('Umbrales calibrados')
            self._estado.setStyleSheet('color:#7dca7d; font-size:11px;')
        self.cambiado.emit()
