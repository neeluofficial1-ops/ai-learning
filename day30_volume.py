import numpy as np
from scipy.io import wavfile

rate , data = wavfile.read("cooker.wav")
x = data / 32768
if x.ndim > 1:
    x= x.mean(axis = 1)

size = 1600
start = 1 * rate
window = x[start : start + size]

for gain in [1 , 3]:
    w = window * gain

    rms = np.sqrt(np.mean(w ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    print("gain:", gain, "rms:", round(rms,4),"zcr:", round(zcr , 4))