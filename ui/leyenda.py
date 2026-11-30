"""
Leyenda de las flechitas que se dibujan sobre el espectrograma.

Las marcas van en cuatro filas (ver ui/markers.py) y cada fila tiene sus
colores; sin una leyenda a la vista no hay forma de saber qué es cada una.
Se arma a partir de las mismas constantes de color que usan los dibujos, así
que si se cambia un color o se agrega un tipo, la leyenda lo sigue sola.
"""
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt

from core.clasificador import TIPOS_DETECTOR
from ui import markers


def _flecha(color, texto: str) -> str:
    return (f'<span style="color:{color.name()}; font-size:13px;">▼</span>'
            f'&nbsp;{texto}')


def leyenda_html() -> str:
    sep = '&nbsp;&nbsp;&nbsp;'
    tipos = sep.join(_flecha(markers.color_vocalizacion(t), t)
                     for t in TIPOS_DETECTOR)
    filas = [
        # De arriba hacia abajo, igual que se ven en el espectrograma.
        '<b>Fila de arriba:</b> ' + _flecha(markers.COLOR_MANUAL, 'tus marcas manuales')
        + ' (cada tipo de captura con el color de su botón). Si abriste el audio '
          'desde la comparación, ahí va <b>lo anotado en la planilla</b>, con el '
          'color de su tipo.',
        '<b>Detector de tipos:</b> ' + tipos,
        '<b>Filas de abajo (detectores viejos):</b> '
        + _flecha(markers.COLOR_FUERTE, 'sonido fuerte') + sep
        + _flecha(markers.COLOR_AUTO, 'USV por coincidencia de bandas'),
    ]
    return '<br>'.join(filas)


class Leyenda(QLabel):
    """Etiqueta con la leyenda, para poner debajo de un espectrograma."""

    def __init__(self, parent=None):
        super().__init__(leyenda_html(), parent)
        self.setTextFormat(Qt.RichText)
        self.setWordWrap(True)
        self.setStyleSheet('font-size:11px; color:#bbb; padding:2px 4px;')
