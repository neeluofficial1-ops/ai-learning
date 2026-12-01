import numpy as np
import joblib
from scipy.io import wavfile

rate, data = wavfile.read("cooker.wav")
data = data / 32768

model = joblib.load("whistle_model.pkl")

win = int(rate * 0.1)
features = []
times = []
for start in range(0, len(data) - win, win):
    w = data[start:start + win]
    rms = np.sqrt(np.mean(w**2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    features.append([rms, zcr])
    times.append(start / rate)

x = np.array(features)

pred = model.predict(x)
print("whistle windows:", sum(pred), "/", len(pred))

# ---- Day 28: count only after 'need' continuous whistle windows ----
need = 2
min_gap = 3.0
count = 0
last_time = -100
run = 0

for i in range(len(pred)):
    if pred[i] == 1:
        run = run + 1
    else:
        run = 0

    if run == need:
        start = times[i - need + 1]
        if start - last_time >= min_gap:
            count = count + 1
            last_time = start
            print("Whistle", count, "at", round(start, 1), "sec")

print("Total:", count)

print("--- 9.0 to 11.0 sec windows ---")
for i in range(len(pred)):
    if 9.0 <= times[i] <= 11.0:
        print(round(times[i], 2), pred[i])