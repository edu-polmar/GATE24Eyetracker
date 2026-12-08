import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gaze_mapping import SCREEN_W, SCREEN_H

FONT_PATH = None
FONT_CANDIDATES = ['arial.ttf', 'calibri.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf']

def load_font(size):
    for name in ([FONT_PATH] if FONT_PATH else[]) + FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError('No TrueType font found. Set FONT_PATH in text_display.py to a .ttf file.')


def _load_font(size):
    for name in ([FONT_PATH] if FONT_PATH else []) + FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError('No TrueType font found. Set FONT_PATH in text_display.py to a .ttf file.')

def wrap(text, font, max_width):
    lines = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            lines.append('')
            continue
        current = ''
        for word in paragraph.split():
            test = f'{current} {word}'.strip()
            if font.getlength(test) <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)

    return lines

def render_text_page(path, font_size=44, line_spacing=110, margin_x=160, margin_y=140, background=(255,255,255), color=(0,0,0)):
    with open(path, encoding='utf-8-sig') as f:
        text=f.read()

    font = load_font(font_size)
    lines = wrap(text, font, SCREEN_W - 2 * margin_x)

    max_lines = (SCREEN_H - 2 * margin_y) // line_spacing
    if len(lines) > max_lines:
        print(f'WARNING: the text has {len(lines)} lines but only {max_lines} fit on the screen. Shorten the text or lower line_spacing/font_size. The rest is cut off.')
        lines = lines[:max_lines]

    img = Image.new('RGB', (SCREEN_W, SCREEN_H), background)
    draw = ImageDraw.Draw(img)
    layout = []
    for i, line in enumerate(lines):
        y_top = margin_y + i * line_spacing
        y_center = y_top + line_spacing // 2
        if line:
            draw.text((margin_x, y_center), line, font=font, fill=color, anchor='lm')
            layout.append({'line': i + 1, 'y_top': y_top, 'y_bottom': y_top + line_spacing, 'x_left': margin_x, 'x_right': int(margin_x + font.getlength(line)), 'text': line})

    bgr = np.ascontiguousarray(np.array(img)[:,:, ::-1])
    return bgr, layout

def save_layout(layout, filename):
    fieldnames = [
        'line'
        'y_top'
        'y_bottom'
        'x_left'
        'x_right'
        'text'
    ]

    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['line', 'y_top', 'y_bottom', 'x_left', 'x_right', 'text'])
        writer.writeheader()
        writer.writerows(layout)

def line_count(path, font_size=44, line_spacing=110, margin_x=160, margin_y=140):
    with open(path, encoding='utf-8-sig') as f:
        text = f.read()
    font= _load_font(font_size)
    rows = len(wrap(text, font, SCREEN_W - 2 * margin_x))
    return rows, (SCREEN_H - 2 * margin_y) // line_spacing