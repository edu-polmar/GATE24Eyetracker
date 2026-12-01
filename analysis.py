import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/matte5_supertest1.csv')


df['x_smooth'] = df['rel_x'].rolling(5, center=True, min_periods=1).median()
df['y_smooth'] = df['rel_y'].rolling(5, center=True, min_periods=1).median()

fig, axes = plt.subplots(3, 1, figsize =(12, 10))

axes[0].plot(df['t'], df['x_smooth'])
axes[0].set_title('Horizontal eyemovement over time')
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Relative x-position')

axes[1].plot(df['t'], df['y_smooth'], color='orange')
axes[1].set_title('Vertical eyemovement over time')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Relative y-position')

axes[2].scatter(df['x_smooth'], df['y_smooth'], c=df['t'], cmap='cividis', s=5)
axes[2].invert_yaxis()
axes[2].set_title('Eyemovement (color=time)')
axes[2].set_xlabel('Relative x')
axes[2].set_ylabel('Relative y')

plt.tight_layout()
plt.savefig('matte5_supertest1.png', dpi=200)
plt.show()

print(f'Proportion of frames without facedetection: {df['rel_x'].isna().mean():.1%}')