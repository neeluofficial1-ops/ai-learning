import numpy as np
import joblib
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

rate,data = wavfile.read("cooker.wav")
x = data / 32768
if x.ndim > 1:
    x = x.mean(axis = 1)

size = 1600
whistles = [(2, 5.5), (5.8, 8.7), (11.8, 15.0), (15.8, 24.5)]

windows = []
labels = []

for i in range(len(x) // size ):
    t = i * size / rate
    label = 0
    for s,e in whistles:
        if s <= t <= e:
            label = 1
    windows.append(x[i*size : (i + 1) * size])
    labels.append(label)

def features(w):
    rms = np.sqrt(np.mean(w ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    return [rms , zcr]

w_train , w_test , y_train , y_test = train_test_split(
    windows , labels,test_size = 0.2,random_state=42
)

aug_x = []
aug_y = []
for w,label in zip(w_train,y_train):
    for gain in [0.5,1,2,4]:
        aug_x.append(features(w * gain))
        aug_y.append(label)

print("x rows:",len(aug_x),"y rows:",len(aug_y))

model = RandomForestClassifier(random_state=42)
model.fit(aug_x , aug_y)

for gain in [1,3]:
    x_test = [features(w * gain)for w in w_test]
    print("gain:",gain,"accuracy:",round(model.score(x_test,y_test),3))

joblib.dump(model , "Whistle_model2.pkl")