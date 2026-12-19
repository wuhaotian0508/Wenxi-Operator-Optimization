import time
import subprocess
import spidev
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 128, 32

def gpio(pin, value):
    subprocess.run(
        ["gpio_operate", "set_value", "0", str(pin), str(value)],
        check=True,
        stdout=subprocess.DEVNULL
    )

for pin in (25, 2):
    subprocess.run(
        ["gpio_operate", "set_direction", "0", str(pin), "1"],
        check=True,
        stdout=subprocess.DEVNULL
    )

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 500000
spi.mode = 0

def cmd(*values):
    gpio(25, 0)
    spi.writebytes(list(values))

def data(values):
    gpio(25, 1)
    spi.writebytes(values)

# 复位
gpio(2, 1)
time.sleep(0.05)
gpio(2, 0)
time.sleep(0.05)
gpio(2, 1)
time.sleep(0.1)

# 初始化 SSD1305
cmd(0xAE)
cmd(0xD5, 0xF0)
cmd(0xA8, 0x1F)
cmd(0xD3, 0x00)
cmd(0x40)
cmd(0xA1)
cmd(0xC8)
cmd(0xDA, 0x12)
cmd(0x81, 0x7F)
cmd(0xD8, 0x05)
cmd(0xD9, 0x62)
cmd(0xDB, 0x30)
cmd(0xA4)  # 显示显存内容
cmd(0xA6)  # 正常显示
cmd(0xAF)  # 打开屏幕

# 绘制黑底白字
img = Image.new("1", (WIDTH, HEIGHT), 0)
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13
    )
except OSError:
    font = ImageFont.load_default()

draw.text((2, 0), "Hello World!", font=font, fill=1)
draw.text((2, 16), "ASR READY", font=font, fill=1)

# 将图像转换成 SSD1305 的 4 页显存数据
pixels = img.load()

for page in range(4):
    cmd(0xB0 + page, 0x04, 0x10)
    buffer = []
    for x in range(WIDTH):
        byte = 0
        for bit in range(8):
            y = page * 8 + bit
            if pixels[x, y]:
                byte |= (1 << bit)
        buffer.append(byte)
    data(buffer)

spi.close()
print("OLED text displayed!")
