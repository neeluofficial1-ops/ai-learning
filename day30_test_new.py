import numpy as np
import joblib
from scipy.io import wavfile

model = joblib.load("whistle_model2.pkl")

rate , data = wavfile.read("new_cooker.wav")
x = data / 32768
if x.ndim > 1:
    x = x.mean(axis=1)

size = 1600

def features(w):
    rms = np.sqrt(np.mean(w ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    return [rms , zcr]

x = [features(x[i * size : (i + 1)* size])for i in range(len(x) // size)]
pred = model.predict(x)
print("whistle windows:",sum(pred),"/",len(pred))

need = 2
min_gap = 3.0
run = 0
last_time = -100
starts = []

for i , p in enumerate(pred):
    t = i * size / rate
    if p == 1:
        run = run + 1
    else:
        run = 0
    if run == need and t - last_time > min_gap:
        starts.append(round(t , 1))
        last_time = t
print("starts:",starts)
print("model count:",len(starts),"real count: 3")
def show(file ,sec):
    r , d = wavfile.read(file)
    a = d / 32768
    if a.ndim > 1:
        a = a.mean(axis=1)
    f = features(a[int(sec * r) : int (sec * r) + size])
    print(file , sec ,"rms:",round(f[0],4),"zcr:",round(f[1],4))

show("cooker.wav",1)
show("cooker.wav",3)
show("new_cooker.wav",1)
show("new_cooker.wav",4)