import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

sr,audio = wavfile.read("cooker.wav")
audio = audio / 32768.0
win = int(sr * 0.1)

whistles = [(2, 5.5), (5.8, 8.7), (11.8, 15.0), (15.8, 24.5)]

x = []
y = []
for start in range(0,len(audio)-win,win):
    chunk = audio[start:start+win]
    t = start / sr
    rms = np.sqrt(np.mean(chunk ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(chunk)))) / 2
    x.append([rms,zcr])

    label = 0
    for s, e in whistles:
        if s <= t <= e:
            label = 1
    y.append(label)

x = np.array(x)
y = np.array(y)
print("whistle windows:",y.sum(), "noise windows:",len(y) - y.sum())

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size=0.2 , random_state=42)

model = RandomForestClassifier(random_state = 42)
model.fit(x_train , y_train)

pred = model.predict(x_test)
print("Accuracy:",accuracy_score(y_test,pred))
print(confusion_matrix(y_test,pred))
import joblib
joblib.dump(model,"whistle_model.pkl")
print("model saved!")