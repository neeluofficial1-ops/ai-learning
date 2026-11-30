import numpy as np
import joblib
from scipy.io import wavfile

rate , data = wavfile.read("cooker.wav")
data = data / 32768

model = joblib.load("whistle_model.pkl" )

win = int(rate * 0.1)
features = []
times = []
for start in range(0 , len(data)-win , win):
    w = data[start:start+win]
    rms = np.sqrt(np.mean(w**2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    features.append([rms,zcr])
    times.append(start / rate)

x = np.array(features)

pred  = model.predict(x)
print("whsitle windows:",sum(pred),"/",len(pred))

min_gap = 3.0
count = 0
last_time = -100
prev = 0
for i in range(len(pred)):
    t = times[i]
    if pred[i] == 1 and prev == 0 and t - last_time >= min_gap:
        count = count + 1
        last_time = t
        print("whistle",count,"at",round(t,1),"sec")
    prev = pred[i]

print("Total whistles:",count)