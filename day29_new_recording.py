import numpy as np
import joblib 
from scipy.io import wavfile

model = joblib.load("whistle_model.pkl")

rate , data = wavfile.read("new_cooker.wav")
data = data / 32768
if data.ndim > 1:
    data = data.mean(axis = 1)
size = len(data) // 256
x=[]
times = []
for i in range(256):
    w = data[i*size:(i+1)*size]
    rms = np.sqrt(np.mean(w**2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    x.append([rms,zcr])
    times.append(i * size / rate)

pred = model.predict(x)
need = 2 
run = 0
starts = []
for i in range(len(pred)):
    if pred[i] == 1:
        run = run + 1
        if run == need:
            starts.append(times[i])
    else:
        run = 0

real_count = 3

print("whistle windows:",sum(pred),"of",len(pred))
print("rms min:",min(r[0] for r in x),"max:",max(r[0] for r in x))

print("whistle starts:",starts)
print("model count:",len(starts))
print("real count:",real_count)