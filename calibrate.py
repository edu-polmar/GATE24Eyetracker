import csv
import time

import cv2 as cv
import numpy as np

from gaze_mapping import calibration_points, SCREEN_W, SCREEN_H

window = 'calibration'
columns = ['screen_x', 'screen_y', 'rel_x', 'rel_y', 'iris_diam', 'amount']

def fullscreen():
    cv.namedWindow(window, cv.WND_PROP_FULLSCREEN)
    cv.setWindowProperty(window, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)


def wait_for_spacebar(text):
    fullscreen()
    picture = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)
    cv.putText(picture, text, (80, SCREEN_H // 2), cv.FONT_HERSHEY_SIMPLEX, 1.1, (255,255,255), 2, cv.LINE_AA)
    cv.imshow(window, picture)
    while True:
        button = cv.waitKey(50) & 0xFF
        if button ==32:
            return True
        if button == 27:
            return False


def calibrate(get_rel, filename, points=None, secperpoint=2.5 ,point=2.5, glom_sec=1.0):

    if points is None:
        points = calibration_points()
    fullscreen()

    rows = []
    for sx, sy in points:
        picture = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)
        cv.circle(picture, (sx, sy), 18, (255,255,255), -1, cv.LINE_AA)
        cv.circle(picture, (sx, sy), 4, (0,0,255), -1, cv.LINE_AA)
        cv.imshow(window, picture)

        drawings = []
        start = time.perf_counter()
        while True:
            tid = time.perf_counter() - start
            if tid > secperpoint:
                break
            m = get_rel()
            if m is not None and tid > glom_sec:
                drawings.append(m)
            if cv.waitKey(1) & 0xFF == 27:
                return None

        if len(drawings) >= 5:
            median = np.median(np.array(drawings), axis = 0)
        else:
            median = [np.nan, np.nan, np.nan]
            print(f'WARNING: too litle data for point ({sx}, {sy}): {len(drawings)}')
        rows.append([sx, sy, *median, len(drawings)])

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    print(f'calibration saved as: {filename}')
    return rows