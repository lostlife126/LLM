#!/usr/bin/env python3
# Генератор эталонов для tests/test_image.cpp: настоящий Pillow даёт и входные
# файлы (PNG, JPEG), и ожидаемые пиксели. Запускается вручную, результат —
# tests/image_fixtures.h, лежащий в репозитории: тесты Pillow не требуют.
# Версия Pillow записывается в заголовок результата.
import io, sys
import PIL
from PIL import Image

def lcg_image(h, w, seed):
    state = seed
    px = bytearray()
    for _ in range(h * w * 3):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        px.append((state >> 16) & 255)
    return Image.frombytes("RGB", (w, h), bytes(px))

def smooth_image(h, w, seed):
    # Плавная картинка с диагональным градиентом и ступенькой: JPEG на ней не
    # превращается в шум, и подвыборка цвета видна.
    px = bytearray()
    for y in range(h):
        for x in range(w):
            r = (x * 255 // max(w - 1, 1))
            g = (y * 255 // max(h - 1, 1))
            b = ((x + y) * 3 + seed) % 256
            if (x // 5 + y // 7) % 2 == 0:
                r = 255 - r
            px += bytes((r, g, b))
    return Image.frombytes("RGB", (w, h), bytes(px))

def cpp_bytes(name, data):
    out = ["const unsigned char %s[] = {" % name]
    line = "   "
    for i, b in enumerate(data):
        line += " 0x%02x," % b
        if (i + 1) % 16 == 0:
            out.append(line)
            line = "   "
    if line.strip():
        out.append(line)
    out.append("};")
    return "\n".join(out)

def cpp_hex(name, data):
    h = data.hex()
    out = ["const char %s[] =" % name]
    for i in range(0, len(h), 96):
        out.append('    "%s"' % h[i:i + 96])
    out[-1] += ";"
    return "\n".join(out)

lines = ["// Сгенерировано tests/data/make_image_fixtures.py (Pillow %s). Не править." % PIL.__version__,
         "#ifndef LLM_TESTS_IMAGE_FIXTURES_H_",
         "#define LLM_TESTS_IMAGE_FIXTURES_H_", "", "// clang-format off", ""]

# --- ресайз ---
cases = []
resize_in = lcg_image(7, 5, 12345)
sizes = [(12, 9), (3, 2), (7, 9), (4, 5), (14, 3), (2, 10), (5, 5), (7, 5)]
for fi, (fname, flt) in enumerate((("bilinear", Image.BILINEAR), ("bicubic", Image.BICUBIC))):
    for (h, w) in sizes:
        out = resize_in.resize((w, h), resample=flt)
        cases.append((fname, h, w, out.tobytes()))
lines.append(cpp_hex("kResizeSource", resize_in.tobytes()))
lines.append("struct ResizeCase { int filter; int height; int width; const char* pixels; };")
for i, (fname, h, w, data) in enumerate(cases):
    lines.append(cpp_hex("kResize%d" % i, data))
lines.append("const ResizeCase kResizeCases[] = {")
for i, (fname, h, w, data) in enumerate(cases):
    lines.append("    {%d, %d, %d, kResize%d}," % (0 if fname == "bilinear" else 1, h, w, i))
lines.append("};")
# Много размеров подряд: разные отношения входа и выхода проверяют границы
# окон (округления xmin/xmax) и обе очерёдности проходов.
import random
rnd = random.Random(2024)
rand_source = lcg_image(16, 16, 4711)
lines.append(cpp_hex("kRandomResizeSource", rand_source.tobytes()))
lines.append("struct RandomResize { int filter; int in_h; int in_w; int out_h; int out_w; const char* pixels; };")
rcases = []
for i in range(50):
    in_h, in_w = rnd.randint(1, 16), rnd.randint(1, 16)
    out_h, out_w = rnd.randint(1, 14), rnd.randint(1, 14)
    flt = i % 2
    src = rand_source.crop((0, 0, in_w, in_h))
    out = src.resize((out_w, out_h), resample=Image.BILINEAR if flt == 0 else Image.BICUBIC)
    lines.append(cpp_hex("kRandomResize%d" % i, out.tobytes()))
    rcases.append((flt, in_h, in_w, out_h, out_w, i))
lines.append("const RandomResize kRandomResizes[] = {")
for (flt, in_h, in_w, out_h, out_w, i) in rcases:
    lines.append("    {%d, %d, %d, %d, %d, kRandomResize%d}," % (flt, in_h, in_w, out_h, out_w, i))
lines.append("};")
# Больше: 23 x 17 -> 5 x 3, чтобы сработал вертикальный проход первым.
big = lcg_image(31, 11, 777)
lines.append(cpp_hex("kResizeBigSource", big.tobytes()))
for name, flt in (("Bilinear", Image.BILINEAR), ("Bicubic", Image.BICUBIC)):
    lines.append(cpp_hex("kResizeBigDown%s" % name, big.resize((9, 4), resample=flt).tobytes()))
    lines.append(cpp_hex("kResizeBigUp%s" % name, big.resize((20, 50), resample=flt).tobytes()))


# --- PNG ---
import zlib, struct

def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc: return a
    return b if pb <= pc else c

def filter_row(kind, row, prev, bpp):
    out = bytearray()
    for i, x in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        if kind == 0: v = x
        elif kind == 1: v = x - a
        elif kind == 2: v = x - b
        elif kind == 3: v = x - ((a + b) >> 1)
        else: v = x - paeth(a, b, c)
        out.append(v & 255)
    return bytes([kind]) + bytes(out)

def pack_row(samples, depth):
    if depth == 8:
        return bytes(samples)
    out = bytearray()
    per = 8 // depth
    for i in range(0, len(samples), per):
        v = 0
        group = samples[i:i + per]
        for s in group:
            v = (v << depth) | s
        v <<= depth * (per - len(group))
        out.append(v)
    return bytes(out)

ADAM7 = [(0,0,8,8),(4,0,8,8),(0,4,4,8),(2,0,4,4),(0,2,2,4),(1,0,2,2),(0,1,1,2)]

def make_png(w, h, color, depth, pixel, interlace, palette=None, level=6, only_filter=None):
    # pixel(x, y) -> список отсчётов; фильтры строк идут по кругу 0..4.
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    bpp = max(1, channels * depth // 8)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    raw = bytearray()
    row_counter = 0
    for (x0, y0, dx, dy) in passes:
        xs = list(range(x0, w, dx))
        ys = list(range(y0, h, dy))
        if not xs or not ys:
            continue
        prev = bytes(len(pack_row([0] * (len(xs) * channels), depth)))
        for y in ys:
            samples = []
            for x in xs:
                samples += pixel(x, y)
            row = pack_row(samples, depth)
            raw += filter_row(row_counter % 5 if only_filter is None else only_filter, row, prev, bpp)
            prev = row
            row_counter += 1
    ihdr = struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, 1 if interlace else 0)
    body = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    if palette is not None:
        body += chunk(b"PLTE", bytes(palette))
    comp = zlib.compress(bytes(raw), level)
    half = len(comp) // 2   # IDAT в двух кусках: склейка тоже проверяется
    body += chunk(b"IDAT", comp[:half]) + chunk(b"IDAT", comp[half:]) + chunk(b"IEND", b"")
    return body

def expected_rgb(png_bytes):
    im = Image.open(io.BytesIO(png_bytes))
    im.load()
    rgb = im.convert("RGB")
    return rgb.size, rgb.tobytes()

png_cases = []   # (имя, png, (w, h), rgb)
def add_png(name, data):
    (w, h), rgb = expected_rgb(data)
    png_cases.append((name, data, w, h, rgb))

def to_png(im, **kw):
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()

base = lcg_image(9, 13, 4242)
add_png("Rgb6", to_png(base))
add_png("Rgb0", to_png(base, compress_level=0))
add_png("Rgb9", to_png(base, compress_level=9, optimize=True))
rgba = base.convert("RGBA")
rgba.putalpha(lcg_image(9, 13, 99).convert("L"))
add_png("Rgba", to_png(rgba))
add_png("Gray", to_png(base.convert("L")))
add_png("GrayAlpha", to_png(base.convert("LA")))
pal = base.quantize(7)
add_png("Palette8", to_png(pal))
add_png("Palette8Many", to_png(base.quantize(100)))
add_png("Palette4", to_png(base.quantize(11), bits=4))
add_png("Palette2", to_png(base.quantize(3), bits=2))
add_png("Palette1", to_png(base.quantize(2), bits=1))
add_png("Bilevel", to_png(base.convert("1")))
# Руками: серый 2 и 4 бита, чересстрочные, все фильтры строк, ширина не кратна
# байту. Ожидание — всё равно от Pillow.
def gray_pixel(depth):
    return lambda x, y: [((x * 5 + y * 3) ^ (x * y)) & ((1 << depth) - 1)]
add_png("Gray2", make_png(13, 11, 0, 2, gray_pixel(2), False))
add_png("Gray4", make_png(13, 11, 0, 4, gray_pixel(4), False))
add_png("Gray8Interlaced", make_png(13, 11, 0, 8, gray_pixel(8), True))
def rgb_pixel(x, y):
    return [(x * 19 + y * 7) & 255, (x * y * 3) & 255, (255 - x * 11 + y) & 255]
add_png("Rgb8Interlaced", make_png(11, 9, 2, 8, rgb_pixel, True))
add_png("Rgb8Plain", make_png(11, 9, 2, 8, rgb_pixel, False))
def noise_pixel(x, y):
    s = (x * 7919 + y * 104729 + 13) & 0x7FFFFFFF
    out = []
    for _ in range(3):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out.append((s >> 16) & 255)
    return out
for f in range(5):
    add_png("Filter%d" % f, make_png(21, 9, 2, 8, noise_pixel, False, only_filter=f))
    add_png("Filter%dBpp1" % f, make_png(21, 9, 0, 8, lambda x, y: [noise_pixel(x, y)[0]], False, only_filter=f))
add_png("Rgb8Tiny", make_png(1, 1, 2, 8, rgb_pixel, True))
add_png("Rgb8Wide", make_png(70, 2, 2, 8, rgb_pixel, False, level=9))
ppal = [(i * 37) & 255 for i in range(3 * 16)]
add_png("Palette4Interlaced", make_png(10, 9, 3, 4, lambda x, y: [(x + 2 * y) & 15], True, palette=ppal))
add_png("Rgba8Interlaced", make_png(7, 6, 6, 8, lambda x, y: rgb_pixel(x, y) + [(x * 40) & 255], True))
lines.append("struct PngCase { const char* name; int width; int height; const char* png; const char* rgb; };")
for i, (name, data, w, h, rgb) in enumerate(png_cases):
    lines.append(cpp_hex("kPng%d" % i, data))
    lines.append(cpp_hex("kPngRgb%d" % i, rgb))
lines.append("const PngCase kPngCases[] = {")
for i, (name, data, w, h, rgb) in enumerate(png_cases):
    lines.append('    {"%s", %d, %d, kPng%d, kPngRgb%d},' % (name, w, h, i, i))
lines.append("};")

# --- JPEG ---
jpeg_cases = []
def add_jpeg(name, im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", **kw)
    data = b.getvalue()
    dec = Image.open(io.BytesIO(data))
    dec.load()
    rgb = dec.convert("RGB")
    jpeg_cases.append((name, data, rgb.size[0], rgb.size[1], rgb.tobytes()))

photo = smooth_image(19, 37, 5)
noisy = lcg_image(19, 37, 31337)
for q in (95, 60):
    add_jpeg("Q%d_444" % q, photo, quality=q, subsampling=0)
    add_jpeg("Q%d_422" % q, photo, quality=q, subsampling=1)
    add_jpeg("Q%d_420" % q, photo, quality=q, subsampling=2)
add_jpeg("Noisy_420", noisy, quality=85, subsampling=2)
add_jpeg("Noisy_444_Q100", noisy, quality=100, subsampling=0)
add_jpeg("Gray", photo.convert("L"), quality=80)
add_jpeg("Even_420", smooth_image(14, 20, 4), quality=85, subsampling=2)
add_jpeg("Even_422", smooth_image(14, 20, 4), quality=85, subsampling=1)
for wdt in (6, 4, 5):
    add_jpeg("W%d_420" % wdt, lcg_image(9, wdt, 21 + wdt), quality=90, subsampling=2)
    add_jpeg("W%d_422" % wdt, lcg_image(9, wdt, 31 + wdt), quality=90, subsampling=1)
add_jpeg("Odd_420", smooth_image(17, 31, 9), quality=75, subsampling=2)
add_jpeg("Tiny_420", smooth_image(3, 2, 9), quality=75, subsampling=2)
add_jpeg("One", smooth_image(1, 1, 9), quality=75)
add_jpeg("Aligned_420", smooth_image(32, 16, 3), quality=90, subsampling=2)
add_jpeg("Optimized_420", photo, quality=90, subsampling=2, optimize=True)
add_jpeg("Progressive_444", photo, quality=90, subsampling=0, progressive=True)
add_jpeg("Progressive_420", photo, quality=75, subsampling=2, progressive=True)
add_jpeg("Progressive_Gray", photo.convert("L"), quality=80, progressive=True)
add_jpeg("Progressive_Noisy", noisy, quality=85, subsampling=2, progressive=True)
import subprocess, tempfile, os
def add_jpeg_convert(name, im, sampling):
    # PIL не пишет 4:4:0 и 4:1:1; их пишет ImageMagick, читает по-прежнему PIL.
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.ppm")
        dst = os.path.join(d, "out.jpg")
        im.save(src)
        subprocess.check_call(["convert", src, "-sampling-factor", sampling, "-quality", "85", dst])
        data = open(dst, "rb").read()
    dec = Image.open(io.BytesIO(data)); dec.load()
    rgb = dec.convert("RGB")
    jpeg_cases.append((name, data, rgb.size[0], rgb.size[1], rgb.tobytes()))
add_jpeg_convert("Subsample_440", photo, "1x2")
add_jpeg_convert("Subsample_411", photo, "4x1")
add_jpeg_convert("Subsample_Odd440", smooth_image(13, 9, 2), "1x2")
try:
    add_jpeg("Restart_420", photo, quality=85, subsampling=2, restart_marker_blocks=2)
    add_jpeg("RestartRows_444", photo, quality=85, subsampling=0, restart_marker_rows=1)
except Exception as e:
    sys.stderr.write("нет restart: %s\n" % e)
# Больше кадров: несколько строк MCU у прогрессивного 4:2:0 и длинные серии EOB.
mix = smooth_image(27, 41, 11)
noise = lcg_image(27, 41, 5)
mixed = Image.blend(mix, noise, 0.15)
add_jpeg("Big_420", mixed, quality=70, subsampling=2)
add_jpeg("BigProgressive_420", mixed, quality=70, subsampling=2, progressive=True)
add_jpeg("BigProgressive_444_Q30", mixed, quality=30, subsampling=0, progressive=True)
try:
    add_jpeg("ProgressiveRestart_420", mixed, quality=70, subsampling=2, progressive=True, restart_marker_blocks=3)
except Exception as e:
    sys.stderr.write("нет restart у прогрессивного: %s\n" % e)

# Цветовое пространство: те же байты, но без JFIF и с идентификаторами R, G, B
# (RGB без преобразования), либо с Adobe-меткой transform = 0 / 1.
def segments(data):
    out = [(0, 2)]
    i = 2
    while i < len(data):
        assert data[i] == 0xFF
        m = data[i + 1]
        ln = (data[i + 2] << 8) | data[i + 3]
        out.append((i, i + 2 + ln))
        if m == 0xDA:
            return out, i + 2 + ln
        i += 2 + ln
    raise ValueError

def retag(data, ids=None, adobe=None, drop_jfif=True):
    segs, scan_data = segments(data)
    body = bytearray(b"\xff\xd8")
    for (a, b) in segs[1:]:
        seg = bytearray(data[a:b])
        m = seg[1]
        if m == 0xE0 and drop_jfif:
            continue
        if m == 0xC0 and ids:
            for k in range(3):
                seg[10 + 3 * k] = ids[k]
        if m == 0xDA and ids:
            for k in range(3):
                seg[5 + 2 * k] = ids[k]
        body += seg
        if m == 0xDB and adobe is not None and not body.count(b"Adobe"):
            body += bytes([0xFF, 0xEE, 0x00, 0x0E]) + b"Adobe" + bytes([0, 100, 0, 0, 0, 0, adobe])
    body += data[scan_data:]
    return bytes(body)

b = io.BytesIO(); photo.save(b, "JPEG", quality=90, subsampling=0)
base444 = b.getvalue()
def add_raw_jpeg(name, data):
    dec = Image.open(io.BytesIO(data)); dec.load()
    rgb = dec.convert("RGB")
    jpeg_cases.append((name, data, rgb.size[0], rgb.size[1], rgb.tobytes()))
add_raw_jpeg("NoJfifYcc", retag(base444))
add_raw_jpeg("IdsRgb", retag(base444, ids=(82, 71, 66)))
add_raw_jpeg("AdobeRgb", retag(base444, adobe=0))
add_raw_jpeg("AdobeYcc", retag(base444, adobe=1))
b = io.BytesIO(); photo.save(b, "JPEG", quality=90, subsampling=2)
add_raw_jpeg("NoJfif420", retag(b.getvalue()))
add_raw_jpeg("IdsRgx", retag(base444, ids=(82, 71, 1)))
add_raw_jpeg("JfifBeatsAdobeRgb", retag(base444, adobe=0, drop_jfif=False))
add_raw_jpeg("JfifBeatsIdsRgb", retag(base444, ids=(82, 71, 66), drop_jfif=False))
# 16-битные таблицы квантования.
try:
    big_q = [[300 + 3 * i for i in range(64)], [400 + i for i in range(64)]]
    add_jpeg("Quant16", photo, qtables=big_q, subsampling=0)
except Exception as e:
    sys.stderr.write("нет 16-битных таблиц: %s\n" % e)
lines.append("struct JpegCase { const char* name; int width; int height; const char* jpeg; const char* rgb; };")
for i, (name, data, w, h, rgb) in enumerate(jpeg_cases):
    lines.append(cpp_hex("kJpeg%d" % i, data))
    lines.append(cpp_hex("kJpegRgb%d" % i, rgb))
lines.append("const JpegCase kJpegCases[] = {")
for i, (name, data, w, h, rgb) in enumerate(jpeg_cases):
    lines.append('    {"%s", %d, %d, kJpeg%d, kJpegRgb%d},' % (name, w, h, i, i))
lines.append("};")

lines.append("")
lines.append("// clang-format on")
lines.append("")
lines.append("#endif  // LLM_TESTS_IMAGE_FIXTURES_H_")
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
