import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

sr,audio = wavfile.read("cooker.wav")
audio = audio / 32768.0

win = int (sr * 0.1)
rms_list = []
times = []

for start in range(0 , len(audio)-win , win):
    chunk = audio[start:start+win]
    rms = np.sqrt(np.mean(chunk ** 2))
    rms_list.append(rms)
    times.append(start / sr)

plt.plot(times , rms_list)
plt.xlabel("time (sec)")
plt.ylabel("loundness (RMS)")
plt.title("cooker whistle loundness")
plt.show()
print("Windows:", len(rms_list))
