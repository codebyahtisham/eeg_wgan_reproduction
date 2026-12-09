# prepare_data.py: download BCI2000, keep 45 subjects, save eegbci_45.npz
"""python prepare_data.py -> eegbci_45.npz"""
import numpy as np, mne
from mne.datasets import eegbci

mne.set_log_level("ERROR")
L, N = 3152, 45                                   # samples per recording, number of subjects
Xo, Xc = [], []                                   # eyes open (run 1), eyes closed (run 2)

for s in range(1, 110):
    raws = [mne.io.read_raw_edf(eegbci.load_data(s, runs=[r])[0], preload=True) for r in (1, 2)]
    if all(r.info["sfreq"] == 160 and r.n_times >= L for r in raws):   # skips odd recordings
        Xo.append(raws[0].get_data()[:, :L]); Xc.append(raws[1].get_data()[:, :L])
    if len(Xo) == N: break

eegbci.standardize(raws[0])                       # clean channel names for the topomaps
norm = lambda X: (X / np.abs(X).max((1, 2), keepdims=True)).astype("float32")   # to [-1, 1]
np.savez("eegbci_45.npz", Xo=norm(np.stack(Xo)), Xc=norm(np.stack(Xc)), ch=np.array(raws[0].ch_names))
print("saved", len(Xo), "subjects")
