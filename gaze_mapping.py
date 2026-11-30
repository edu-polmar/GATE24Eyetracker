import numpy as np

SCREEN_W, SCREEN_H = 1920, 1080

def calibration_points(width=SCREEN_W, height=SCREEN_H, margin=0.1, n=3):
    xs = np.linspace(width * margin, width * (1-margin), n)
    ys = np.linspace(height* margin, height * (1-margin), n)
    return [(int(x), int(y)) for y in ys for x in xs]

def attributes(rel, deg):
    rel = np.atleast_2d(np.asarray(rel, float))
    x, y = rel[:, 0], rel[:,1]
    one = np.ones_like(x)
    if deg == 1:
        return np.column_stack([one, x, y])
    if deg ==2:
        return np.column_stack([one, x, y, x*y, x**2, y**2])
    raise ValueError('deg must be 1 or 2')

def adjust(rel, screen, deg=1):
    rel = np.asarray(rel, float)
    screen = np.asarray(screen, float)
    ok = ~np.isnan(rel).any(axis=1)
    koef, *_ = np.linalg.lstsq(attributes(rel[ok], deg), screen[ok], rcond=None)
    return {'deg': deg, 'koef': koef}

def onto_screen(model, rel):
    return attributes(rel, model['deg']) @ model['koef']

def margin_of_error(model, rel, screen):
    guess = onto_screen(model, rel)
    return np.linalg.norm(guess - np.asarray(screen, float), axis=1)

def validate(rel, screen, deg=1):
    rel = np.asarray(rel, float)
    screen = np.asarray(screen, float)
    wrong = []
    for i in range(len(rel)):
        keep = np.arange(len(rel)) !=i
        model = adjust(rel[keep], screen[keep], deg)
        wrong.append(margin_of_error(model, rel[i:i + 1], screen[i:i +1])[0])
    return np.array(wrong)

def pixels_to_deg(px, dis_cm, screenwidth_cm, width_px=SCREEN_W):
    cm = np.asarray(px, float) * screenwidth_cm / width_px 
    return np.degrees(np.arctan(cm / dis_cm))