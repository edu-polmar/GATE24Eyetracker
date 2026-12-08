import argparse
import json
import os
import sys
import time
import csv

import cv2 as cv
import mediapipe as mp
import numpy as np

from calibrate import calibrate, wait_for_spacebar, window
from text_display import render_text_page, save_layout
from trial_paths import trial_dir, trial_name

#version control
print(mp.__file__)
print(hasattr(mp, 'solutions'))
print(mp.__version__)


# ------ SETTINGS ------
DEFAULTS = {
    'participant': 'admin', #output video file name
    'text_language':'swedish_01',
    'folder': 'data',
    'text_file': 'texts/swedish_01.txt',
    'show_camera': False,
    'font_size': 44,
    'line_spacing': 110,
}

def load_settings():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help='JSON file with settings (made by menu.py)')
    args = parser.parse_args()
    settings = dict(DEFAULTS)
    if args.config:
        with open(args.config, encoding='utf-8') as f:
            settings.update(json.load(f))
    return settings

SETTINGS = load_settings()
Participant = SETTINGS['participant']
Text_language = SETTINGS['text_language']
Folder = SETTINGS['folder']
Text_file = SETTINGS['text_file']
Show_camera = SETTINGS['show_camera']

FPS = 20.0
LEFT_EYE = {'iris': [474, 475, 476, 477], 'corner': (362, 263), 'lid': (386, 375)}
RIGHT_EYE = {'iris': [469, 470, 471, 472], 'corner': (33, 133), 'lid': (159, 145)}
COLOR_EYE = (255, 0, 255) #purple


#------ Mediapipe Face Mesh Setup ------

face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
    )


# ------ Functions ------
def find_camera_index():
    for i in range(5):
        test_cam = cv.VideoCapture(i, cv.CAP_DSHOW)
        works = test_cam.isOpened()
        test_cam.release()
        if works:
            print(f'Camera found at index {i}')
            return i
    return None

def read_video(cam):
    ok, frame = cam.read()
    if ok:
        frame = cv.flip(frame, 1)
    return ok, frame

def find_face(frame, face_mesh):
    h, w = frame.shape[:2]
    results = face_mesh.process(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    landmarks = results.multi_face_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h] for p in landmarks]).astype(int)

def measure_eye(mesh_points, eye):
    (cx, cy), radius = cv.minEnclosingCircle(mesh_points[eye['iris']])
    x_a, x_b = mesh_points[eye['corner'][0]][0], mesh_points[eye['corner'][1]][0]
    y_up, y_down = mesh_points[eye['lid'][0]][1], mesh_points[eye['lid'][1]][1]
    if x_b == x_a or y_down == y_up:
        return None
    return {'x': (cx - x_a) / (x_b - x_a), 'y': (cy - y_up) / (y_down - y_up), 'cx': cx, 'cy': cy, 'radius': radius}

def measure_look(frame, face_mesh):
    mesh_points = find_face(frame, face_mesh)
    if mesh_points is None:
        return None
    r = measure_eye(mesh_points, RIGHT_EYE)
    l = measure_eye(mesh_points, LEFT_EYE)
    if r is None or l is None:
        return None
    return {
        'rel_x': (r['x'] + l['x']) / 2,
        'rel_y': (r['y'] + l['y']) / 2,
        'iris_diam': r['radius'] + l['radius'],
        'right': r, 'left': l,
    }

def get_rel(cam):
    ok, frame = read_video(cam)
    if not ok:
        return None
    m = measure_look(frame, face_mesh)
    if m is None:
        return None
    return (m['rel_x'], m['rel_y'], m['iris_diam'])

def run_session(cam, name, folder, width, height, page):
    if not wait_for_spacebar('Sit still and look at the points on your screen. Press Spacebar to start.'):
        return
    if calibrate(lambda: get_rel(cam), f'{folder}/{name}_calib.csv') is None:
        return
    print('Calibration 1 done')

    out = cv.VideoWriter(f'{folder}/{name}.mp4', cv.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))
    csv_file = open(f'{folder}/{name}.csv', 'w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow(['frame', 't', 'rel_x', 'rel_y', 'right_x', 'right_y', 'left_x', 'left_y', 'iris_diam'])

    try:
        if not wait_for_spacebar('Ready to read? Spacebar = start (press q to quit)'):
            return
        cv.imshow(window, page)
        t0 = time.perf_counter()
        frame_nr = 0

        while True:
            ok, frame = read_video(cam)
            if not ok:
                print('Error: cannot read camera image')
                break

            out.write(frame)
            t = time.perf_counter() - t0
            m = measure_look(frame, face_mesh)

            if m is not None:
                writer.writerow([frame_nr, round(t, 4), m['rel_x'], m ['rel_y'],
                                 m['right']['x'], m['right']['y'],
                                 m['left']['x'], m['left']['y'], m['iris_diam']])
                if Show_camera:
                    for eye in (m['right'], m['left']):
                        cv.circle(frame, (int(eye['cx']), int(eye['cy'])), int(eye['radius']),
                                  COLOR_EYE, 2, cv.LINE_AA)

            else:
                writer.writerow([frame_nr, round(t, 4)] + [float('nan')] * 7)

            frame_nr += 1
            if Show_camera:
                cv.imshow('Iris_detection', frame)
            if cv.waitKey(1) & 0xFF == ord('q'):
                break
        print(f'Saved {frame_nr} frames to {folder}/{name}')
    finally:
        out.release()
        csv_file.close()

    if wait_for_spacebar('Sit still. Spacebar = control calibration'):
        calibrate(lambda: get_rel(cam), f'{folder}/{name}calib_end.csv')
    print('Done')


def main():
    name = trial_name(Participant, Text_language)
    folder = trial_dir(Folder, Participant, Text_language)
    os.makedirs(folder, exist_ok=True)

    page, layout = render_text_page(Text_file, SETTINGS['font_size'], SETTINGS['line_spacing'])
    save_layout(layout, f'{folder}/{name}_layout.csv')
    with open(f'{folder}/{name}_settings.json', 'w', encoding='utf-8') as f:
        json.dump(SETTINGS, f, indent=2)

    cam_index = find_camera_index()
    if cam_index is None:
        print('Error: no camera found')
        sys.exit()
   
    cam = cv.VideoCapture(cam_index, cv.CAP_DSHOW)
    if not cam.isOpened():
        print("Error: Could not open camera.")
        sys.exit()

    width = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
    print(f'Camera resolution: {width}x{height}')

    try:
        run_session(cam, name, folder, width, height, page)

    finally:
        cam.release()
        cv.destroyAllWindows()


# Running main function
if __name__ == "__main__":
    main()