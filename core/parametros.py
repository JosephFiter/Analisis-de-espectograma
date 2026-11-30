"""
Los umbrales del detector, en un solo lugar y modificables.

Antes vivían como constantes de módulo repartidas entre `descriptores.py`,
`clasificador.py` y `tipo_detector.py`. Eso alcanzaba mientras los valores los
fijaba la calibración y no se tocaban más, pero deja afuera lo más útil:
poder mover un umbral desde el programa, volver a medir contra la planilla y
ver si mejoró o empeoró. Para eso los valores tienen que viajar por todo el
recorrido en vez de leerse del módulo.

Los valores por defecto son los calibrados — ver `analisis/calibrar.py` y los
comentarios de cada constante en `core/descriptores.py`, que explican de dónde
sale cada número. `Parametros()` sin argumentos reproduce exactamente el
detector validado.
"""
from dataclasses import dataclass, field, replace
from typing import Tuple

from core import modo


@dataclass(frozen=True)
class Parametros:
    """
    Qué considera el detector que es una vocalización, y de qué tipo.

    Los siete primeros son los que se exponen en el programa: son los que
    mueven la aguja. El resto se deja acá por completitud, para que no haya
    ningún número de la detección escondido en otro archivo.
    """

    # ── Qué cuenta como llamada ──────────────────────────────────────────────
    umbral_desvios: float = 4.0
    """Umbral adaptativo por audio: cuántas desviaciones estándar tiene que
    sobresalir una llamada sobre el ruido de ese audio. Pedido en la reunión:
    un umbral específico para cada audio, calculado sin contar las
    vocalizaciones, con la cantidad de desviaciones fija para arrancar.

    Cómo se calcula (DetectorTipos._umbrales_por_zona):

    1. Una primera pasada con el umbral fijo `snr_min_db` encuentra las
       vocalizaciones obvias.
    2. La banda de búsqueda se parte en zonas de 5 kHz. Para cada zona se
       toma, en cada instante del audio, su punto más fuerte, salvo en los
       instantes de las vocalizaciones (±50 ms): así la propia llamada no
       infla la cuenta.
    3. El umbral de la zona es la media de esos puntos más `umbral_desvios`
       veces su desviación estándar.
    4. Una segunda pasada busca con el umbral de cada zona.

    Por qué por zona y no uno solo: dentro de cada frecuencia el ruido varía
    igual en todo el rango (unos 5-6 dB de desvío), pero sus picos raros no:
    abajo de 40 kHz llegan a 22-31 dB, entre 50 y 65 kHz a 11-19. Con un
    umbral por zona la zona baja, más ruidosa, se vuelve más exigente y las
    tranquilas más permisivas. Es lo que deja buscar desde 35 kHz.

    Medido sobre las 217 anotadas (piso de la banda en 38 kHz, sin el resto
    de los cambios de esa fecha):

        desvíos   halladas  bien   falsos
        (fijo)      189      178     47
         3.0        211      190    828
         4.0        205      195     99   ← elegido
         4.5        198      186     56
         5.0        192      180     42
         5.5        184      174     27

    Se eligió 4 porque es el que más halla y mejor clasifica; los falsos
    positivos no se usan para decidir, porque una detección sin anotar puede
    ser una vocalización real que no se anotó. En 0 (o infinito) se usa el
    umbral fijo `snr_min_db` en una sola pasada, como antes.

    Costo: el audio se recorre dos veces, así que tarda el doble."""

    snr_min_db: float = 18.0
    """Cuántos dB tiene que sobresalir el pico sobre el fondo de su banda.
    Con el umbral adaptativo activo (`umbral_desvios`), éste es el de la
    primera pasada, la que encuentra las vocalizaciones obvias.

    PENDIENTE: medido sobre las 217 anotadas, este valor deja afuera 56 — el
    26% — y la cátedra lo marcó caso por caso ("pocos decibeles, pero se ve").
    La llamada anotada más débil llega a 11.9 dB. Bajarlo a secas no sirve: el
    fondo llega a 14.8 dB en su percentil 90, así que un corte plano por debajo
    de eso inunda de falsos positivos (probado: 2.5% de precisión). Hace falta
    separar la llamada del fondo por otra vía que no sea la energía sola."""

    conc_min: float = 0.50
    """Qué parte del exceso de energía cae alrededor del pico, de 0 a 1.
    Separa un tono de un golpe. El 0.75 del detector viejo perdía casi todas
    las llamadas con armónico, que reparten su energía en dos bandas.

    PENDIENTE: este valor rechaza 22 de las 217 anotadas; con 0.30 serían 2, y
    medido en una ablación de 4 sesiones bajarlo no agregó ni un falso
    positivo."""

    f0_min_hz: float = 35_000.0
    f0_max_hz: float = 70_000.0
    """Dónde se busca la fundamental. El techo evita tomar el armónico por
    fundamental.

    Bajado de 38 a 35 kHz junto con el umbral adaptativo por zona, que hace
    más exigente la zona baja y ruidosa. Había una Flat de 80 ms y 41 dB a
    34 kHz (11izq_d20260211_t7, 70.4 s) que el detector no podía ver. Con 35
    kHz se encuentra y sale Flat Gol; con 32 kHz se pierde otra Flat Gol.

    Historia: el piso de 38 kHz dejaba afuera 27 de las 217 anotadas — el 12% —
    y la cátedra lo marcó explícitamente ("pegada a la banda de ruido y por
    debajo de 40 kHz", "parece harmonic entre 30 y 60 kHz; el detector no
    parece preparado para ese rango").

        piso      anotadas que deja afuera
        30 kHz              1
        32 kHz              4
        36 kHz             16
        38 kHz             27    ← el anterior

    Medido en una ablación de 4 sesiones, bajarlo a 32 kHz no agregó ni un
    falso positivo. Para llamadas aversivas de 22 kHz habría que bajarlo más."""

    min_duracion_ms: float = 5.0
    """Duración mínima. Lo más corto que esto son chasquidos y moteado."""

    ruido_bajo_max: float = 0.40
    """Fracción máxima de la banda de abajo de 25 kHz encendida.

    Mata el ruido mecánico: un golpe en la jaula es una raya vertical que
    prende todo el espectro, y tiene tanto pico en la banda USV como una
    llamada, así que por energía sola no se lo puede separar.

    El valor no se toca, pero el filtro ya no se aplica a todos los frames:
    ver `ruido_bajo_f0_hz`, que es donde está la corrección."""

    ruido_bajo_f0_hz: float = 48_000.0
    """Por encima de esta fundamental, el veto de `ruido_bajo` no se aplica.

    El filtro de ruido grave estaba vetando llamadas buenas, y el motivo no
    era el umbral sino que se aplicaba a todo. El veto tiene sentido sólo
    cuando la fundamental está pegada al ruido: ahí lo que el detector toma
    por llamada suele ser **la punta de arriba del manchón** que sube desde
    0 kHz, y la energía de abajo es la prueba de que es un solo objeto. Si la
    fundamental está bien despegada son dos sonidos distintos y lo que pase
    abajo de 25 kHz no dice nada de la llamada.

    Medido sobre las 217 anotadas, contra el detector anterior:

        corte      halladas   falsos   precisión
        (ninguno)   178        50       77.7%    ← antes
        48 kHz      180        50       77.9%    ← elegido
        45 kHz      181        52       77.4%

    Con 48 kHz entran dos Flat que antes se perdían — 11izq_d20260211_t7 a
    55.27 s (31.6 dB de tono limpio, `ruido_bajo` 0.42, el único filtro que lo
    rechazaba) y 1sinmarca_d20260209_t2 a 81.5 s — sin un solo falso positivo
    nuevo y sin perder ninguna de las que ya encontraba.

    Con 45 kHz entra una tercera, pero también dos falsos cuya fundamental cae
    en 45.9 y 47.9 kHz: todavía demasiado cerca del ruido.

    En infinito el filtro se comporta como antes de esta corrección."""

    # ── De qué tipo es ───────────────────────────────────────────────────────
    corte_armonico: float = 0.40
    """En qué fracción de los frames tiene que haber energía en 2·f0 para
    considerar que la llamada tiene armónico. Primer corte del árbol. Se
    compara contra `frac_armonico_propio`, el que ya pasó el control de
    tiempo (ver control_arm_hasta_ms).

    Bajó de 0.55 a 0.40 junto con ese control. Sin control, en 0.55 había
    harmonic reales con armónico en justo 50-52% de los frames (llamadas
    cortas: 5 de 10 frames) que salían Flat o FM, y bajar el corte sin
    control convertía Flat en harmonic. Con el control, 0.40 y 0.45 dan lo
    mismo; entre 0.40 y 0.50 casi no hay llamadas de ningún tipo.

    La tabla de abajo es la calibración anterior, sin control de tiempo.

    Va de la mano de `tol_armonico`: el corte sólo significa algo si lo que se
    cuenta son armónicos y no moteado. Barrido de ancho × corte sobre las
    anotadas, promediando los recalls de las tres clases:

        ancho   corte   harmonic    Flat      FM   promedio
        ±8%      0.60     93.3%    66.7%   100.0%    86.7%   ← antes
        ±3%      0.55     93.3%    77.8%   100.0%    90.4%   ← elegido
        ±2%      0.55     91.8%    77.8%   100.0%    89.9%"""

    control_arm_desde_ms: float = 10.0
    control_arm_hasta_ms: float = 100.0
    """Control de tiempo del armónico, en ms antes del comienzo y después del
    final de la llamada. Un frame cuenta como armónico sólo si 2·f0 supera
    lo que hay en esa misma banda en esos tramos vecinos (percentil 90).

    Es lo que separa el armónico real del moteado de ~97-105 kHz: el moteado
    se repite a los costados de la llamada, el armónico no. Ejemplo:
    1sinmarca_d20260211_t8 a 34.7 s (Flat) tiene una mancha en 97 kHz que
    coincide con la línea de 48 kHz, pero la misma mancha aparece 40 ms más
    allá; sin control daba 61% de armónico y salía harmonic.

    La ventana no pasa de 100 ms a propósito: un intento anterior de
    descontar el fondo de la banda en una ventana larga borraba los
    armónicos de las llamadas vecinas de la ráfaga (ver tol_armonico), que
    suelen estar a ~200 ms. Con 40 ms no alcanzaba: el moteado se repite
    cada 50-60 ms y el control caía entre dos manchas; y en llamadas largas
    de las que el contorno toma sólo un pedazo (22der_d20260210_t4, 50.2 s)
    la ventana caía adentro de la misma llamada.

    Validación completa (364 anotadas, Excel del 2026-11-02), mismas 303
    encontradas y 71 falsos en todos los casos:

        control       corte   tipo bien   viejas   nuevas
        sin control   0.55      92.7%      94.6%    88.8%   ← antes
        10-40 ms      0.40      95.7%      97.1%    92.9%
        10-100 ms     0.40      96.4%      97.1%    94.9%   ← elegido

    Descartar en los tramos vecinos los frames donde hay fundamental no
    cambió ninguna llamada; no se dejó.

    Sólo lo usa el clasificador (`frac_armonico_propio`); `frac_armonico`
    queda como estaba porque también lo usa el rescate del detector.
    Con `control_arm_hasta_ms = 0` el control queda apagado."""

    corte_recorrido_fm: float = 2.00
    """Cuánto puede moverse el contorno (kHz, percentil 90 menos percentil 10)
    para seguir contando como plano. Separa Flat de FM."""

    corte_desvio_fm: float = 0.8
    """Separa Flat de FM por la desviación estándar de la frecuencia a lo
    largo de la llamada (kHz), como se pidió en la reunión. Reemplaza a
    `corte_recorrido_fm`.

    En las anotadas que el detector encuentra, las Flat llegan hasta 0.53
    kHz de desvío y las FM empiezan en 1.20: el corte va en el medio. El
    recorrido (percentil 90 menos 10) también las separaba; el mínimo y
    máximo separa peor, porque un ganchito al principio o al final de una
    Flat ya la hace parecer FM. En infinito se usa el recorrido."""

    flat_gol_min_ms: float = 30.0
    """Duración mínima de una Flat Gol: una Flat fuerte y larga, sin
    armónico. Es su propia categoría, no una Flat ni una FM. Definida en la
    reunión: mínimo 30 ms. En la comparación, una Flat de la planilla con esta
    duración o más cuenta como Flat Gol. En infinito la categoría se apaga."""

    flat_gol_snr_db: float = 20.0
    """Cuán fuerte tiene que ser una Flat Gol: dB del pico sobre el fondo."""

    flat_gol_max_desvio_khz: float = 1.0
    """Cuánto puede variar la frecuencia de una Flat Gol (desviación estándar
    del contorno, kHz). Se le deja variar un poco más que a una Flat común
    (corte_desvio_fm, 0.8) para no ser exigente, pero no tanto como a una FM:
    en las anotadas, las Flat tienen hasta 0.53 kHz y las FM desde 1.20.

    Medido con todo lo de esa fecha junto: de las 5 Flat de la planilla que
    duran 30 ms o más, 4 salen Flat Gol. La que falta es una llamada débil de
    30 ms a 61 kHz que se mide en 27 ms y con la frecuencia inestable."""

    zona_ruido_min_db: float = field(default_factory=modo.umbral_zona_ruido_db)
    """Las detecciones en zona de ruido (ver ZONAS_RUIDO_KHZ en
    core/revision.py) con menos fuerza que esto se descartan; las demás salen
    como dudosa. Lo fija el modo con que se abre el programa (core/modo.py):
    0 en modo todo (no se descarta ninguna), 24 dB en modo limpio. No se
    guarda en la configuración, para que un modo no contagie al otro."""

    dudosa_margen_db: float = 0.0
    """Una llamada con armónico pasa a 'dudosa' si el trazo de arriba (2·f0)
    suena más que esto por encima del de abajo (f0), en nivel absoluto. En
    una armónica de verdad el de abajo suena igual o más. En infinito no se
    marca ninguna."""

    corte_modulacion: float = 2.55
    """Separa harmonic de complex_harmonic. Sólo se usa si se desactiva
    AGRUPAR_ARMONICAS en core/clasificador.py."""

    # ── Internos: no se exponen, pero acá están ──────────────────────────────
    snr_ext_db: float = 10.0
    """Umbral para estirar la llamada una vez encontrada. Más bajo que
    snr_min_db porque una llamada entra y sale gradualmente: con un umbral
    único la duración medida salía a la mitad de la anotada."""

    ext_hueco_ms: float = 2.0
    """Baches que se toleran al medir la duración de la llamada, en ms.

    El problema: al estirar la llamada desde su parte fuerte, el detector se
    cortaba en el primer instante que no llegaba a snr_ext_db, o donde el
    pico de la banda saltaba a un ruido en otra frecuencia. En una llamada
    débil eso pasa enseguida, y la duración salía cortísima: una Flat de 45
    ms se medía en 9. Para Flat Gol, que se define por durar 30 ms o más,
    medir bien la duración es lo central.

    Con esto la llamada se sigue por su propia frecuencia y un bache corto no
    la corta (Analizador._seguir). Medido sobre llamadas anotadas: con 1 ms
    se queda corta, con 3 a veces se pasa; con 2 la Flat de 45 ms da 46, la de
    25 da 25.6 y la de 30 da 27.

    Sólo cambia la duración. Si se usa para todo el contorno, los instantes
    débiles que agrega no muestran el armónico, la fracción con armónico baja
    y llamadas harmonic pasan a sin armónico: probado, "tipo distinto" subía
    de 10 a 27.

    En 0 se mide como antes."""

    snr_armonico_db: float = 10.0
    """Cuánto tiene que sobresalir el armónico. Va más bajo que snr_min_db
    porque el armónico suele venir bastante más débil que la fundamental."""

    tol_armonico: float = 0.03
    """Ancho de la ventana donde se busca el armónico, como fracción de 2·f0.

    Estuvo en 0.08 y era el error más caro del clasificador. El test toma el
    **máximo** de la ventana y lo compara contra `snr_armonico_db`; con ±8%
    sobre 100 kHz la ventana mide ±8 kHz, unos 33 bins, y el máximo de 33 bins
    de ruido supera 10 dB casi siempre. No medía armónico, medía lo rugosa que
    es la banda de ~98-108 kHz, que es donde vive el moteado del equipo.

    Comprobado corriendo el mismo test en frecuencias donde un armónico es
    imposible, sobre el Flat de 11izq_d20260211_t7 a 55.27 s:

        múltiplo de f0      ±8%     ±3%
        2.00 (el armónico)  0.61    0.39
        2.15 (no existe)    0.58    0.00
        1.70 (no existe)    0.00    0.00

    Con ±8% el control da casi lo mismo que el armónico: el descriptor no
    distinguía nada. Esa llamada se tipificaba harmonic y la planilla dice
    Flat; con ±3% sale Flat.

    Por qué no se puede tapar la banda del artefacto y listo: el armónico de
    una llamada real cae justo ahí. De las 195 harmonic anotadas, 2·f0 tiene
    mediana 94.7 kHz y 90 caen dentro de 95-110 kHz. Y lo permanente ya está
    descontado — `r_db` divide por la mediana temporal de cada bin, así que un
    tono fijo se cancela solo; lo que sobrevive es el moteado, que titila y
    por eso ninguna mediana lo borra.

    Intento fallido, para no repetirlo: descontar el fondo local de esa banda
    para que el artefacto se cancele solo empeora en las doce combinaciones
    probadas — las llamadas vienen en ráfagas, así que los vecinos de una
    llamada con armónico son otras llamadas con armónico y el descuento borra
    la señal buena."""

    broad_max: float = 0.25
    """Fracción máxima de la banda de análisis encendida a la vez."""

    # ── Segunda puerta: llamadas con la fundamental débil ────────────────────
    snr_entrada_arm_db: float = 22.0
    """Cuántos dB tiene que llegar un pico de la banda del armónico para abrir
    la segunda puerta del detector. En infinito la puerta queda cerrada y el
    detector se comporta como antes de agregarla.

    Va más alto que `snr_min_db` a propósito: es una entrada secundaria y lo
    que entre por acá no tuvo que probar nada en la banda de la fundamental."""

    snr_f0_debil_db: float = 10.0
    """Cuánto tiene que haber en la mitad de esa frecuencia para aceptar que
    es un armónico y no un sonido suelto. Es el mínimo que se le pide a una
    fundamental que ya sabemos débil; con el umbral normal no entraría
    ninguna, que es justo el problema que la puerta viene a resolver."""

    arm_entrada_min_hz: float = 87_500.0
    arm_entrada_max_hz: float = 95_000.0
    """Dónde se busca ese pico. La banda es angosta y eso es lo que hace que
    la puerta no ensucie. Medido sobre tres sesiones, 754.000 frames, mirando
    qué fracción de los disparos cae sobre una vocalización anotada:

        sub-banda        dispara     útiles
        72.5-87.5 kHz     0.01%      0-30%    ← casi nunca es una llamada
        87.5-95.0 kHz     0.02%     48-64%    ← elegida
        95.0-100  kHz     2.15%      4-5%     ← el moteado del equipo

    Con el piso en 72 kHz la puerta entraba 4 anotadas y 17 falsos positivos;
    subiéndolo a 87.5 entra 2 anotadas y **ningún** falso. Y el techo importa
    tanto como el piso: arriba de 95 kHz la puerta dispararía cien veces más
    seguido y casi siempre por el artefacto."""

    analisis_min_hz: float = 30_000.0
    analisis_max_hz: float = 110_000.0
    """Banda donde se mide la energía de banda ancha. Va más arriba que
    banda_f0 porque tiene que incluir el armónico, y empieza en 30 kHz porque
    abajo hay ruido de sala permanente: medirla sobre el espectro completo
    hace que casi todo frame parezca de banda ancha y el filtro termina
    descartando las llamadas en vez del ruido."""

    banda_baja_max_hz: float = 25_000.0
    """Techo de la banda 'audible' que delata al ruido mecánico."""

    # ── Rescate de tramos cortos: umbral adaptativo al ruido local ───────────
    rescate_z_min: float = 7.0
    """Cuántos desvíos tiene que sobresalir del ruido de su alrededor una
    llamada para rescatarla aunque su tramo fuerte sea corto.

    El problema que resuelve: el detector exige `min_duracion_ms` de frames
    por encima de `snr_min_db` *antes* de estirar la llamada con el umbral
    bajo. Una llamada que pasa 18 dB en pocos frames y después se estira a
    veinte o treinta queda afuera sin llegar a medirse. Medido sobre las 217
    anotadas, era el motivo de 20 de las 35 que no encontraba — más que la
    energía baja, que explica 8.

    Rescatarlas a todas trae ruido: los tramos cortos son sobre todo
    chasquidos. Por eso a un tramo corto se le pide más que a uno normal:
    que, ya estirado, dure `rescate_min_frames`, que tenga armónico, y que
    sobresalga `rescate_z_min` desvíos sobre el ruido de los
    `ventana_ruido_s` segundos que lo rodean.

    El desvío se mide local y no por audio porque las grabaciones cambian
    adentro: el percentil 90 del ruido anda en 10 dB casi todo el tiempo,
    pero hay tramos de 2 s que suben a 17-22 dB cuando la rata se mueve. Un
    umbral único queda corto en unos y largo en los otros. Se usan mediana y
    MAD en vez de promedio y desvío estándar para que la propia llamada, o
    una ráfaga de llamadas, no infle la vara.

    Medido sobre las 217 anotadas (fusión de partidas activa en todas):

        z mínimo   halladas  bien  falsos  precisión
        (sin z)       191     180    53     78.0%
         6            191     180    51     78.6%
         7            189     178    47     79.7%   ← elegido
         8            187     176    47     79.6%

    Contra el detector sin rescate ni fusión (182 / 171 / 50 / 78.1%) mejora
    todos los números a la vez. En infinito el rescate queda apagado.

    Intento descartado, para no repetirlo: reemplazar `snr_min_db` por un
    umbral adaptativo (mediana local + k·MAD, con piso y techo) en la puerta
    principal. Barrido con k de 5 a 8 y ventanas de 1 y 2 s, se mueve sobre
    la misma curva que bajar o subir el umbral fijo — k=6 da 187 halladas con
    75 falsos, k=7 da 173 con 41 — sin ganarle en ningún punto."""

    rescate_min_frames: float = 20.0
    """Frames que tiene que durar un tramo corto rescatado una vez estirado
    (a hop 128 y 250 kHz, unos 10 ms). Los chasquidos no se estiran."""

    rescate_frac_armonico: float = 0.55
    """Fracción de frames con armónico que se le pide a un tramo rescatado.
    Entre las detecciones de tramo corto, las reales tienen armónico casi
    siempre y el ruido casi nunca."""

    ventana_ruido_s: float = 1.0
    """Segundos a cada lado con los que se mide el ruido local para el
    rescate. Una llamada dura ~30 ms: en 2 s es menos del 2% de los datos y
    no mueve la mediana. Con 2 s por lado no mejoró nada."""

    fusion_ms: float = 50.0
    """Dos detecciones seguidas a menos de esto, con la misma fundamental,
    son una sola llamada partida en dos y se juntan.

    Pasaba porque el tramo fuerte de una llamada se corta en un bache de
    energía, y las dos mitades se miden con el mismo contorno: salen con la
    f0 idéntica. La segunda mitad contaba como falso positivo. Medido: 7 de
    los 50 falsos eran esto, y juntar a 50 ms los elimina sin perder ninguna
    hallada (a 60 ms ya se pierde una). En 0 la fusión queda apagada."""

    # ── Comodidades ──────────────────────────────────────────────────────────

    @property
    def banda_f0(self) -> Tuple[float, float]:
        return (self.f0_min_hz, self.f0_max_hz)

    @property
    def banda_analisis(self) -> Tuple[float, float]:
        return (self.analisis_min_hz, self.analisis_max_hz)

    def con(self, **cambios) -> 'Parametros':
        """Copia con algunos valores cambiados: `p.con(snr_min_db=20)`."""
        return replace(self, **cambios)

    def difiere_de_calibrado(self) -> dict:
        """
        Qué valores están cambiados respecto de los calibrados.

        Sirve para avisar en los resultados de una validación que los números
        no salieron con la configuración validada, que es justo lo que más
        confunde cuando se comparan dos corridas.
        """
        base = Parametros()
        return {c: (getattr(base, c), getattr(self, c))
                for c in self.__dataclass_fields__
                if getattr(base, c) != getattr(self, c)}


# Los valores con los que se midió el detector. Tenerlo con nombre propio hace
# que "volver a lo calibrado" sea explícito en vez de un Parametros() suelto.
CALIBRADOS = Parametros()
