#!/usr/bin/env python3
"""Probador CNN de caña para KDE Plasma (Qt/PipeWire).
F8: captura. F9: reconectar pantalla. Ctrl+Alt+F: salir.
Después de clasificar: Seguir o Enter para otra captura; F sale.
No guarda imágenes ni solicita etiquetas.
"""
import argparse
import os
import sys
import time
import tempfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault('QT_MEDIA_BACKEND', 'ffmpeg')
import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QRect, QTimer, QPoint, QObject, Slot, ClassInfo
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget, QPushButton
from PySide6.QtDBus import QDBusConnection, QDBusInterface, QDBusMessage
from PySide6.QtMultimedia import QScreenCapture, QMediaCaptureSession, QVideoSink

MODELO_PREDETERMINADO = str(Path(__file__).resolve().parent / 'modelo_david.keras')
CLASES = ('no madura', 'madura negra', 'madura española')
TEXTOS = ('No madura', 'Madura (caña negra)', 'Madura (caña española)')


def buscar_modelo(explicito):
    if explicito:
        ruta = Path(explicito).expanduser().resolve()
        if not ruta.is_file():
            raise FileNotFoundError(ruta)
        return ruta
    predeterminado = Path(MODELO_PREDETERMINADO)
    if predeterminado.is_file():
        return predeterminado
    for origen in (Path.cwd(), Path(__file__).resolve().parent):
        for raiz in (origen, *origen.parents):
            for base in (raiz, raiz / 'proyecto'):
                directo = base / 'modelo_david.keras'
                if directo.is_file():
                    return directo.resolve()
                candidatos = list((base / 'resultados_david').glob('*/modelo_david.keras'))
                if candidatos:
                    return max(candidatos, key=lambda p: p.stat().st_mtime).resolve()
    raise FileNotFoundError('No encontré modelo_david.keras. Usa --modelo RUTA.')


def preparar(imagen):
    imagen = imagen.convertToFormat(QImage.Format.Format_RGBA8888)
    ancho, alto = imagen.width(), imagen.height()
    filas = np.frombuffer(imagen.constBits(), dtype=np.uint8).reshape(alto, imagen.bytesPerLine())
    rgb = filas[:, :ancho * 4].reshape(alto, ancho, 4)[:, :, :3].copy()
    pil = Image.fromarray(rgb).resize((64, 96), Image.Resampling.LANCZOS)
    # El modelo ya contiene Rescaling(1/255).
    return np.asarray(pil, dtype=np.float32)[None, ...]


def mostrar_probabilidades(probs):
    print('Probabilidades: ' + ' | '.join(f'{c}: {float(p):.2%}' for c, p in zip(CLASES, probs)), flush=True)


class Marco(QWidget):
    # Señal visual de sincronización: siempre fuera de la región de la CNN.
    MARCA = QRect(10, 10, 22, 22)
    COLORES = ('#f51bd2', '#13e7a2', '#edc71a', '#7853f4')

    def __init__(self, modelo, ruta_modelo, ancho, pantalla):
        super().__init__()
        self.modelo, self.ruta_modelo = modelo, ruta_modelo
        self.pantalla, self.ancho = pantalla, ancho
        self.estado = 'conectando'
        self.marco = QRect()
        self.captura = QImage()
        self.probs = None
        self.fecha_captura = None
        self.punto = QPoint(pantalla.size().width() // 2, pantalla.size().height() // 2)
        self.aviso = 'Selecciona la pantalla en el portal de KDE…'
        self.inicio_captura = 0.0
        self.ultimo_pulso = 0.0
        self.indice_marca = 0
        self.marcas_validas = set()
        self.candidato = QImage()
        self.pintado = False
        self.recibidos = 0
        self.ultimo_error = ''
        self.cerrando = False
        self.reiniciando = False
        self.interactivo = False
        self.setWindowTitle('Probador de caña — F8 captura')
        self.base_flags = (Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint |
                           Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowFlags(self.base_flags | Qt.WindowType.WindowTransparentForInput |
                            Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(pantalla.geometry())
        self.botones = []
        for texto in ('Seguir',):
            boton = QPushButton(texto, self)
            boton.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            boton.setCursor(Qt.CursorShape.PointingHandCursor)
            boton.setStyleSheet('QPushButton { background:#202c35; color:white; border:1px solid #94d8be; border-radius:7px; padding:6px; font-size:12px; } QPushButton:hover { background:#17664d; }')
            boton.clicked.connect(self.seguir)
            boton.hide()
            self.botones.append(boton)
        self.stream = QScreenCapture(self)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.session.setScreenCapture(self.stream)
        self.session.setVideoSink(self.sink)
        if not os.environ.get('WAYLAND_DISPLAY'):
            self.stream.setScreen(pantalla)
        self.sink.videoFrameChanged.connect(self.recibir_frame)
        self.stream.errorOccurred.connect(self.error_captura)
        self.stream.activeChanged.connect(self.cambio_activo)
        self.timer_captura = QTimer(self)
        self.timer_captura.setInterval(60)
        self.timer_captura.timeout.connect(self.intentar_captura)
        self.timer_reinicio = QTimer(self)
        self.timer_reinicio.setSingleShot(True)
        self.timer_reinicio.timeout.connect(self.iniciar)

    def iniciar(self):
        if self.cerrando:
            return
        self.reiniciando = False
        self.estado = 'conectando'
        self.ultimo_error = ''
        self.recibidos = 0
        self.stream.setActive(True)

    def mostrar_marco(self):
        if not self.isVisible():
            self.showFullScreen()
        self.mover_marco(self.punto)

    def cambio_activo(self, activo):
        if not activo and not self.cerrando and not self.reiniciando:
            if self.estado in ('seguir', 'capturando', 'conectando'):
                self.error_captura(None, self.ultimo_error or 'Se detuvo la transmisión de pantalla.')
            elif self.estado == 'congelado':
                self.ultimo_error = 'Se detuvo la transmisión de pantalla.'
                print(self.ultimo_error, flush=True)

    def error_captura(self, error, mensaje):
        if self.cerrando or self.reiniciando or error == QScreenCapture.Error.NoError:
            return
        self.ultimo_error = mensaje or str(error)
        print(f'Error de pantalla ({error}): {self.ultimo_error}', file=sys.stderr, flush=True)
        self.timer_captura.stop()
        if self.estado == 'congelado':
            return  # Permite registrar la predicción ya realizada.
        self.candidato = QImage()
        self.estado = 'error'
        self.aviso = 'Captura interrumpida · F8/F9 para reconectar'
        self.mostrar_marco()

    def reconectar(self):
        if self.cerrando or self.reiniciando:
            return
        self.reiniciando = True
        self.timer_captura.stop()
        self.candidato = QImage()
        self.captura = QImage()
        self.probs = None
        for boton in self.botones:
            boton.hide()
        self.modo_interactivo(False)
        self.hide()  # No cubrir el diálogo de autorización del portal.
        self.estado = 'conectando'
        self.stream.setActive(False)
        self.timer_reinicio.start(350)
        print('Reconectando. Selecciona nuevamente la pantalla completa.', flush=True)

    def escala(self, imagen):
        if self.width() <= 0 or self.height() <= 0:
            raise ValueError('El marco aún no tiene tamaño válido.')
        sx, sy = imagen.width() / self.width(), imagen.height() / self.height()
        if sx <= 0 or sy <= 0 or abs(sx / sy - 1) > .04:
            raise ValueError('La pantalla compartida no coincide con la del marco. Usa F9 y selecciona el monitor correcto.')
        return sx, sy

    def recortar(self, imagen):
        sx, sy = self.escala(imagen)
        r = self.marco
        x, y = round(r.x() * sx), round(r.y() * sy)
        w, h = round(r.width() * sx), round(r.height() * sy)
        region = QRect(x, y, w, h)
        if region.isEmpty() or not imagen.rect().contains(region):
            raise ValueError('La región está fuera de la pantalla capturada.')
        resultado = imagen.copy(region)
        if resultado.isNull():
            raise ValueError('La región capturada está vacía.')
        return resultado

    def tiene_marca(self, imagen):
        sx, sy = self.escala(imagen)
        centro = self.MARCA.center()
        x, y = round(centro.x() * sx), round(centro.y() * sy)
        if not imagen.rect().contains(QPoint(x, y)):
            return False
        # Tolerancia para conversiones RGB/YUV del backend de vídeo.
        for nombre in self.marcas_validas:
            esperado = QColor(nombre)
            coincidencias = 0
            for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)):
                punto = QPoint(x + dx, y + dy)
                if not imagen.rect().contains(punto):
                    continue
                real = imagen.pixelColor(punto)
                if max(abs(real.red() - esperado.red()), abs(real.green() - esperado.green()),
                       abs(real.blue() - esperado.blue())) <= 35:
                    coincidencias += 1
            if coincidencias >= 4:
                return True
        return False

    def recibir_frame(self, frame):
        if self.cerrando or self.reiniciando or not frame.isValid():
            return
        if self.estado not in ('conectando', 'capturando'):
            return  # Evitar convertir/copiar toda la pantalla mientras se navega.
        try:
            imagen = frame.toImage()
            if imagen.isNull():
                return
            if self.estado == 'conectando':
                self.estado = 'seguir'
                self.aviso = 'F8: capturar · F9: reconectar · Ctrl+Alt+F: salir'
                self.mostrar_marco()
                return
            if not self.pintado:
                return
            self.recibidos += 1
            if self.tiene_marca(imagen):
                # Este frame ya contiene el nuevo dibujo sin marco ni etiquetas.
                self.finalizar_captura(self.recortar(imagen), sincronizado=True)
                return
            # Alternativa para compositores que no incluyen el overlay en el stream.
            # No usar el frame anterior a F8 ni fotogramas inmediatamente encolados.
            if time.monotonic() - self.inicio_captura >= .18:
                self.candidato = self.recortar(imagen)
        except Exception as e:
            print(f'Error procesando fotograma: {e}', file=sys.stderr, flush=True)
            self.reanudar(f'Error: {e}')

    def mover_marco(self, punto):
        self.punto = punto
        max_ancho = max(64, min(self.width() - 20, int((self.height() - 150) / 1.5)))
        ancho = min(max(64, self.ancho), max_ancho)
        alto = int(ancho * 1.5)
        x = max(8, min(punto.x() - ancho // 2, self.width() - ancho - 8))
        y = max(48, min(punto.y() - alto // 2, self.height() - alto - 88))
        self.marco = QRect(x, y, ancho, alto)
        self.update()

    def modo_interactivo(self, activo):
        if self.interactivo == activo:
            return
        self.interactivo = activo
        flags = self.base_flags
        if not activo:
            flags |= Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus
        self.setWindowFlags(flags)
        handle = self.windowHandle()
        if handle is not None:
            handle.setScreen(self.pantalla)
        self.setGeometry(self.pantalla.geometry())
        self.showFullScreen()
        if activo:
            QTimer.singleShot(0, self.dar_foco)

    def dar_foco(self):
        if self.interactivo and self.estado == 'congelado' and self.isVisible():
            self.activateWindow()
            self.setFocus()

    def cursor_global(self, x, y):
        if self.estado not in ('seguir', 'conectando', 'error'):
            return
        global_pos = QPoint(x, y)
        if not self.pantalla.geometry().contains(global_pos):
            self.marco = QRect()
            self.update()
            return
        self.mover_marco(global_pos - self.pantalla.geometry().topLeft())

    def capturar(self, x, y):
        if self.estado == 'error':
            self.reconectar()
            return
        if self.estado != 'seguir':
            return
        if not self.stream.isActive():
            self.reconectar()
            return
        if not self.pantalla.geometry().contains(QPoint(x, y)):
            return
        self.cursor_global(x, y)
        self.estado = 'capturando'
        self.inicio_captura = time.monotonic()
        self.ultimo_pulso = self.inicio_captura
        self.indice_marca = (self.indice_marca + 1) % len(self.COLORES)
        self.marcas_validas = {self.COLORES[self.indice_marca]}
        self.candidato = QImage()
        self.recibidos = 0
        self.pintado = False
        self.fecha_captura = datetime.now().astimezone().isoformat(timespec='seconds')
        self.update()
        self.timer_captura.start()

    def intentar_captura(self):
        if self.estado != 'capturando':
            self.timer_captura.stop()
            return
        ahora = time.monotonic()
        espera = ahora - self.inicio_captura
        if espera >= 4.0:
            if not self.candidato.isNull():
                self.finalizar_captura(self.candidato, sincronizado=False)
            else:
                print(f'Tiempo de espera agotado. Frames válidos durante F8: {self.recibidos}', flush=True)
                self.reanudar('No llegó una captura utilizable · F8 reintenta · F9 reconecta')
            return
        # Si el compositor emite solo ante cambios, fuerza daño fuera del recorte.
        if ahora - self.ultimo_pulso >= .30:
            self.ultimo_pulso = ahora
            self.indice_marca = (self.indice_marca + 1) % len(self.COLORES)
            self.marcas_validas.add(self.COLORES[self.indice_marca])
            self.update(self.MARCA)
        # Si no vemos la marca pero sí llegan varios frames posteriores, permitir
        # el backend que excluye la ventana superpuesta de la captura.
        if espera >= .85 and self.recibidos >= 3 and not self.candidato.isNull():
            self.finalizar_captura(self.candidato, sincronizado=False)

    def finalizar_captura(self, region, sincronizado):
        self.timer_captura.stop()
        self.estado = 'procesando'
        self.captura = QImage(region)
        self.candidato = QImage()
        if not sincronizado:
            print('Aviso: frame posterior a F8 sin marca de sincronización; verifica que la región congelada esté limpia.', flush=True)
        try:
            salida = np.asarray(self.modelo(preparar(self.captura), training=False))[0]
            if salida.shape != (3,) or not np.isfinite(salida).all():
                raise ValueError('El modelo no devolvió tres probabilidades válidas.')
            self.probs = salida.astype(float)
            mostrar_probabilidades(self.probs)
            self.estado = 'congelado'
            self.modo_interactivo(True)
            self.colocar_botones()
            self.update()
        except Exception as e:
            print(f'Error de inferencia: {e}', file=sys.stderr, flush=True)
            self.reanudar(f'Error: {e}')

    def colocar_botones(self):
        ancho = min(154, self.width() - 32)
        total = ancho
        x = max(8, min(self.marco.center().x() - total // 2, self.width() - total - 8))
        y = self.marco.bottom() + 12
        for i, boton in enumerate(self.botones):
            boton.setGeometry(x + i * (ancho + 6), y, ancho, 35)
            boton.show()

    def seguir(self):
        if self.estado == 'congelado':
            self.reanudar('F8 para otra captura.')

    def reanudar(self, aviso):
        self.timer_captura.stop()
        for boton in self.botones:
            boton.hide()
        self.captura = QImage()
        self.candidato = QImage()
        self.probs = None
        if not self.stream.isActive() or self.ultimo_error:
            self.estado = 'error'
            self.aviso = 'Captura interrumpida · F8/F9 para reconectar'
        else:
            self.estado = 'seguir'
            self.aviso = aviso
        self.modo_interactivo(False)
        self.mover_marco(self.punto)

    def keyPressEvent(self, evento):
        tecla = evento.key()
        if tecla == Qt.Key.Key_F:
            self.close()
        elif tecla == Qt.Key.Key_Escape and self.estado == 'congelado':
            self.seguir()
        elif self.estado == 'congelado' and tecla in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.seguir()
        else:
            super().keyPressEvent(evento)

    def etiqueta(self, painter, texto, y, color):
        fuente = painter.font()
        fuente.setPointSize(12)
        fuente.setBold(True)
        painter.setFont(fuente)
        ancho = min(self.width() - 12, painter.fontMetrics().horizontalAdvance(texto) + 22)
        x = max(6, min(self.marco.center().x() - ancho // 2, self.width() - ancho - 6))
        caja = QRect(x, y, ancho, 32)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 25, 30, 235))
        painter.drawRoundedRect(caja, 7, 7)
        painter.setPen(QColor(color))
        painter.drawText(caja, Qt.AlignmentFlag.AlignCenter,
                         painter.fontMetrics().elidedText(texto, Qt.TextElideMode.ElideRight, ancho - 12))

    def paintEvent(self, evento):
        p = QPainter(self)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        p.fillRect(self.rect(), QColor(0, 0, 0, 0))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        if self.estado == 'capturando':
            p.fillRect(self.MARCA, QColor(self.COLORES[self.indice_marca]))
            self.pintado = True
            return
        if self.estado in ('conectando', 'procesando') or self.marco.isNull():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.estado == 'congelado':
            p.drawImage(self.marco, self.captura)
            pred = int(np.argmax(self.probs))
            color = ('#ffc36b', '#77e3ae', '#77e3ae')[pred]
            titulo = f'{TEXTOS[pred]} · {self.probs[pred]:.1%}'
        elif self.estado == 'error':
            color, titulo = '#ffc36b', 'Captura no disponible'
        else:
            color, titulo = '#76f5c2', 'F8 para clasificar'
        p.setPen(QPen(QColor(color), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        # Borde fuera de la zona que se envía al modelo.
        p.drawRect(self.marco.adjusted(-3, -3, 3, 3))
        self.etiqueta(p, titulo, self.marco.y() - 38, color)
        if self.estado == 'congelado':
            self.etiqueta(p, 'Enter para seguir · F sale', self.marco.bottom() + 48, '#ffffff')
        else:
            self.etiqueta(p, self.aviso, self.marco.bottom() + 9, '#ffffff')

    def closeEvent(self, evento):
        self.cerrando = True
        self.timer_captura.stop()
        self.timer_reinicio.stop()
        self.stream.setActive(False)
        evento.accept()
        QApplication.instance().quit()


@ClassInfo(**{'D-Bus Interface': 'org.cana.Cursor'})
class Puente(QObject):
    def __init__(self, marco):
        super().__init__()
        self.marco = marco
        self.bus = QDBusConnection.sessionBus()
        self.servicio = 'org.cana.Cursor'
        self.nombre = 'cana_cursor_navegable'
        self.kwin = QDBusInterface('org.kde.KWin', '/Scripting', 'org.kde.kwin.Scripting', self.bus)
        self.temporal = None
        self.registrado = False
        self.cargado = False

    @Slot(str, str)
    def mover(self, x, y):
        self.marco.cursor_global(round(float(x)), round(float(y)))

    @Slot(str, str)
    def captura(self, x, y):
        self.marco.capturar(round(float(x)), round(float(y)))

    @Slot()
    def reconectar(self):
        self.marco.reconectar()

    @Slot()
    def salir(self):
        self.marco.close()

    def iniciar(self):
        if not self.bus.isConnected() or not self.kwin.isValid():
            raise RuntimeError('No se encontró KWin por D-Bus (requiere KDE Plasma).')
        if not self.bus.registerService(self.servicio):
            raise RuntimeError('Ya hay otro probador abierto o no se pudo registrar D-Bus.')
        self.registrado = True
        if not self.bus.registerObject('/Cursor', self, QDBusConnection.RegisterOption.ExportAllSlots):
            raise RuntimeError('No se pudo registrar el puente de KWin.')
        self.kwin.call('unloadScript', self.nombre)
        self.temporal = tempfile.TemporaryDirectory(prefix='cana-kwin-')
        archivo = Path(self.temporal.name) / 'cursor.js'
        archivo.write_text(r'''
function enviar(metodo) {
    var p = workspace.cursorPos;
    callDBus("org.cana.Cursor", "/Cursor", "org.cana.Cursor", metodo, String(p.x), String(p.y));
}
workspace.cursorPosChanged.connect(function() { enviar("mover"); });
registerShortcut("CanaCursorCaptura", "Caña: capturar región", "F8", function() { enviar("captura"); });
registerShortcut("CanaCursorReconectar", "Caña: reconectar pantalla", "F9", function() {
    callDBus("org.cana.Cursor", "/Cursor", "org.cana.Cursor", "reconectar");
});
registerShortcut("CanaCursorSalir", "Caña: cerrar probador", "Ctrl+Alt+F", function() {
    callDBus("org.cana.Cursor", "/Cursor", "org.cana.Cursor", "salir");
});
enviar("mover");
''', encoding='utf-8')
        respuesta = self.kwin.call('loadScript', str(archivo), self.nombre)
        if respuesta.type() == QDBusMessage.MessageType.ErrorMessage or not respuesta.arguments() or int(respuesta.arguments()[0]) < 0:
            raise RuntimeError('KWin no pudo cargar el script: ' + respuesta.errorMessage())
        numero = int(respuesta.arguments()[0])
        self.cargado = True
        script = QDBusInterface('org.kde.KWin', f'/Scripting/Script{numero}', 'org.kde.kwin.Script', self.bus)
        respuesta = script.call('run')
        if respuesta.type() == QDBusMessage.MessageType.ErrorMessage:
            raise RuntimeError('KWin no pudo iniciar el script: ' + respuesta.errorMessage())

    def cerrar(self):
        if self.cargado:
            self.kwin.call('unloadScript', self.nombre)
            self.cargado = False
        if self.registrado:
            self.bus.unregisterObject('/Cursor')
            self.bus.unregisterService(self.servicio)
            self.registrado = False
        if self.temporal is not None:
            self.temporal.cleanup()
            self.temporal = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelo', help='Ruta del archivo .keras')
    parser.add_argument('--imagen', help='Probar una imagen directamente, sin capturar pantalla')
    parser.add_argument('--ancho', type=int, default=224, help='Ancho inicial del marco en píxeles lógicos')
    parser.add_argument('--pantalla', type=int, default=0, help='Índice de pantalla Qt')
    args = parser.parse_args()
    ruta = buscar_modelo(args.modelo)
    print(f'Modelo: {ruta}', flush=True)
    import tensorflow as tf
    from modelo_david_inferencia import Aumentos, ModeloDavid
    modelo = tf.keras.models.load_model(ruta, compile=False)
    comprobacion = np.asarray(modelo(np.zeros((1, 96, 64, 3), dtype=np.float32), training=False))
    if comprobacion.shape != (1, 3) or not np.isfinite(comprobacion).all():
        raise ValueError('Se esperaba un modelo con entrada (96,64,3) y tres salidas.')
    if args.imagen:
        with Image.open(Path(args.imagen).expanduser()) as im:
            im = ImageOps.exif_transpose(im).convert('RGB').resize((64, 96), Image.Resampling.LANCZOS)
            entrada = np.asarray(im, dtype=np.float32)[None, ...]
        probs = np.asarray(modelo(entrada, training=False))[0]
        mostrar_probabilidades(probs)
        print('Predicción:', CLASES[int(np.argmax(probs))], flush=True)
        return 0
    modelo(np.zeros((1, 96, 64, 3), dtype=np.float32), training=False)
    app = QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    pantallas = app.screens()
    if not 0 <= args.pantalla < len(pantallas):
        raise ValueError('Índice de pantalla no válido')
    pantalla = pantallas[args.pantalla]
    print(f'Selecciona en el diálogo de KDE la pantalla completa: {pantalla.name()}', flush=True)
    marco = Marco(modelo, ruta, args.ancho, pantalla)
    marco.winId()
    marco.windowHandle().setScreen(pantalla)
    puente = Puente(marco)
    try:
        puente.iniciar()
        app.aboutToQuit.connect(puente.cerrar)
        QTimer.singleShot(0, marco.iniciar)
        print('F8 captura; F9 reconecta; Ctrl+Alt+F cierra.', flush=True)
        return app.exec()
    finally:
        puente.cerrar()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)
