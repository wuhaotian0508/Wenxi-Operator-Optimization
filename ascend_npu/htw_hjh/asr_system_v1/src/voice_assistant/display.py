"""SSD1305 SPI wiring taken from the board's existing oled_text.py."""
import subprocess
import ctypes
import time
from pathlib import Path


class DriverGpio:
    """Call the same vendor GPIO API used by gpio_operate, without forking."""
    def __init__(self):
        self.library = ctypes.CDLL('/usr/lib64/libdrvgpiocfg.so')
        for name in ('gpio_set', 'gpio_direction_set'):
            fn = getattr(self.library, name)
            fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
            fn.restype = ctypes.c_int

    def call(self, name, pin, value):
        result = getattr(self.library, name)(0, pin, value)
        if result != 0:
            raise OSError(f'{name}(0, {pin}, {value}) failed: {result}')


class ConsoleDisplay:
    def show(self, text):
        print('[OLED]', text, flush=True)

    def flash(self):
        print('[OLED] WAKE FLASH', flush=True)

    def close(self):
        pass


class OledDisplay:
    def __init__(self, font=None, bus=0, device=0, dc=25, reset=2, gpio_backend='auto'):
        import spidev
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw = Image, ImageDraw
        self.dc, self.reset = dc, reset
        self.driver_gpio = None
        if gpio_backend != 'subprocess':
            try:
                self.driver_gpio = DriverGpio()
            except OSError:
                if gpio_backend == 'direct':
                    raise
        self.spi = spidev.SpiDev()
        self.spi.open(bus, device)
        self.spi.max_speed_hz, self.spi.mode = 500000, 0
        for pin in (dc, reset):
            if self.driver_gpio is not None:
                self.driver_gpio.call('gpio_direction_set', pin, 1)
            else:
                subprocess.run(['gpio_operate', 'set_direction', '0', str(pin), '1'], check=True,
                               stdout=subprocess.DEVNULL)
        candidates = [font] if font else [
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        ]
        path = next((p for p in candidates if p and Path(p).is_file()), None)
        if path is None:
            self.spi.close()
            raise RuntimeError('Chinese font missing; supply --font /path/to/CJK.ttf or .ttc')
        self.font = ImageFont.truetype(path, 14)
        self.pending, self.offset, self.next_scroll = '', 0, 0
        self.gpio(reset, 1); time.sleep(.05)
        self.gpio(reset, 0); time.sleep(.05)
        self.gpio(reset, 1); time.sleep(.1)
        self.cmd(0xAE, 0xD5, 0xF0, 0xA8, 0x1F, 0xD3, 0, 0x40,
                 0xA1, 0xC8, 0xDA, 0x12, 0x81, 0x7F, 0xD8, 0x05,
                 0xD9, 0x62, 0xDB, 0x30, 0xA4, 0xA6, 0xAF)

    def gpio(self, pin, value):
        if self.driver_gpio is not None:
            self.driver_gpio.call('gpio_set', pin, value)
        else:
            subprocess.run(['gpio_operate', 'set_value', '0', str(pin), str(value)],
                           check=True, stdout=subprocess.DEVNULL)

    def cmd(self, *values):
        self.gpio(self.dc, 0)
        self.spi.writebytes(list(values))

    def _render(self, text):
        image = self.Image.new('1', (128, 32), 0)
        draw = self.ImageDraw.Draw(image)
        lines, line = [], ''
        for char in text:
            if draw.textlength(line + char, font=self.font) > 124:
                lines.append(line)
                line = char
            else:
                line += char
        lines.append(line)
        visible = lines[self.offset:self.offset+2]
        for index, value in enumerate(visible):
            draw.text((2, index*16-2), value, font=self.font, fill=1)
        pixels = image.load()
        for page in range(4):
            self.cmd(0xB0+page, 0x04, 0x10)
            data = [sum((1 << bit) for bit in range(8) if pixels[x, page*8+bit]) for x in range(128)]
            self.gpio(self.dc, 1)
            self.spi.writebytes(data)
        return len(lines)

    def show(self, text):
        self.pending, self.offset = text, 0
        self.lines = self._render(text)
        self.next_scroll = time.monotonic() + 1.5

    def tick(self, now):
        if self.lines > 2 and now >= self.next_scroll:
            self.offset = (self.offset + 2) % self.lines
            self._render(self.pending)
            self.next_scroll = now + 1.5

    def flash(self):
        for _ in range(2):
            self.cmd(0xA7); time.sleep(.10)
            self.cmd(0xA6); time.sleep(.10)

    def close(self):
        self.spi.close()
