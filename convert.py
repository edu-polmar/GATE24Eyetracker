import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from gaze_mapping import (adjust, onto_screen, margin_of_error, validate, SCREEN_W, SCREEN_H)
from trial_paths import trial_dir, trial_name

#----Settings---
Participant, Language = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('admin', 'swedish')
Base = 'data'
deg = 1
max_deviation_dis = 0.10

Folder = trial_dir(Base, Participant, Language)
Name = trial_name(Participant, Language)

#---Calibrate---

cal = pd.read_csv(f'{Folder}/{Name}_calib.csv')
rel_cal = cal[['rel_x', 'rel_y']].to_numpy()
screen_cal = cal[['screen_x', 'screen_y']].to_numpy()

print('leave-one-out-errors at the calibrationpoints:')
for g in (1, 2):
    wrong = validate(rel_cal, screen_cal, g)
    print(f'    deg {g}: avg {np.nanmean(wrong):.0f} px, worst {np.nanmax(wrong):.0f} px')

model = adjust(rel_cal, screen_cal, deg)
print(f'using deg {deg}')

#--control
end_file = f'{Folder}/{Name}_calib_end.csv'
if os.path.exists(end_file):
    end = pd.read_csv(end_file)
    wrong = margin_of_error(model, end[['rel_x', 'rel_y']].to_numpy(), end[['screen_x', 'screen_y']].to_numpy())
    print(f'control calibration (after reading): standard error {np.nanmean(wrong):.0f} px ')

#---convert file
df = pd.read_csv(f'{Folder}/{Name}.csv')
px = onto_screen(model, df[['rel_x', 'rel_y']].to_numpy())
df['gaze_x'] = px[:, 0]
df['gaze_y'] = px[:, 1]

#dis control
df['scale'] = df['iris_diam'] / cal['iris_diam'].median()
df['distance_deviation'] = (df['scale'] - 1).abs() > max_deviation_dis

valid = df['gaze_x'].notna()
print(f'frames without face: {(~valid).mean():.1%}')
print(f"frames where distance deviates > {max_deviation_dis:.0%}: "
      f"{df.loc[valid, 'distance_deviation'].mean():.1%}")

df.to_csv(f'{Folder}/{Name}_pixles.csv', index=False)

fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.add_patch(Rectangle((0, 0), SCREEN_W, SCREEN_H, edgecolor='black', fill=False))
sc = ax.scatter(df['gaze_x'], df['gaze_y'], c=df['t'], cmap='viridis', s=6)
ax.scatter(screen_cal[:, 0], screen_cal[:, 1], marker='x', color='red', s=80, label='calibration points')
ax.set_xlim(-200, SCREEN_W + 200)
ax.set_ylim(SCREEN_H + 200, -200)
ax.set_aspect('equal')

ax.set_xlabel('x (pixels)')
ax.set_ylabel('y (pixels)')
ax.legend(loc='upper right')
fig.colorbar(sc, label='Time (s)', shrink=0.7)
plt.savefig(f'{Folder}/{Name}_pixles.png', dpi=150)
plt.show()