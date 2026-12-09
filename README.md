# eeg_wgan_reproduction

# EEG Data Augmentation with WGAN-GP (Reproduction)

Final project for CPEN 693, Applied Machine Learning, The University of Akron.
Presenter: Ahtisham Saleem

This project reproduces *Improving EEG Signal Classification Accuracy Using Wasserstein Generative Adversarial Networks* (Park, Mahey and Adeniyi, arXiv:2402.09453, 2024). A GAN generates synthetic EEG, which is added to a small training set to see whether it helps a classifier tell eyes open from eyes closed.

## Results at a glance

**Reproduced:** the CNN and FNN baselines (within 4 points of the paper), generated EEG that is far closer to real data than noise (FID), and the overall shape of the power spectrum.

**Not reproduced:** the accuracy gains. Adding generated data lowered accuracy in my setup.

### Classification accuracy (mean over 10 trials)
| Classifier | Real data (mine) | Real + generated (mine) | Paper, real | Paper, real + generated |
|---|---|---|---|---|
| CNN | 75.6% | 67.2% | 79.3% | 96.5% |
| FNN | 62.2% | 59.4% | 64.0% | 83.8% |
| RNN | 57.8% | 52.8% | 75.8% | 87.9% |

### FID (lower means closer to real data)
Generated EEG scored 0.913 (eyes open) and 0.336 (eyes closed), against 37.2 and 6.5 for random noise.

### Power spectrum (red is real, blue is generated)
<img src="results/PSD%20Eyes%20Open.jpg" width="48%"> <img src="results/PSD%20Eyes%20Close.png" width="48%">

The generated signal follows the real spectrum up to about 40 Hz. The alpha bump near 10 Hz is weaker, and the 60 Hz power line peak is wider.

### Topographic maps (top row real, bottom row generated)
<img src="results/Topographic%20Eye%20Open.jpg" width="48%"> <img src="results/Topographic%20Eyes%20close.jpg" width="48%">

For eyes closed, alpha power peaks at the back of the head in both real and generated data, but the generated pattern is more spread out. The eyes open maps from the generator are less smooth.

## My contributions (additional experiments)
1. **Test set exposure check:** the paper does not say whether its GAN saw the test recordings. Training the GAN on all data, including the test recordings, raised CNN accuracy from 67.8% to 91.7%, so this choice can inflate results.
2. **Generated sample count:** adding 0, 100, 200 and 400 recordings per class gave 73.3%, 67.2%, 68.3% and 66.7%, with no clear gain from more synthetic data.

## About the paper
EEG data is scarce and noisy, which makes classifiers overfit. The paper trains a Wasserstein GAN with gradient penalty (WGAN-GP) to generate synthetic EEG, adds it to the training set, and reports accuracy gains of 12 to 20 points on an eyes open vs eyes closed task using the BCI2000 dataset.

## What I did
- Built the WGAN-GP generator and critic in PyTorch from the paper's architecture table, with one GAN per class.
- Wrote three small classifiers (CNN, FNN, GRU RNN), since the paper does not describe its own.
- Reproduced the paper's experiments: classification accuracy with and without generated data, FID, power spectrum plots and topographic maps.
- Used 45 subjects (90 recordings), an 80/20 split by recording, 10,000 GAN iterations (paper: 50,000) and 10 trials (paper: 100) because of compute time.

## How to run
1. Install the packages: `pip install -r requirements.txt`
2. Run `python prepare_data.py`. This downloads BCI2000 from PhysioNet and saves `eegbci_45.npz`.
3. Run `eeg_wgan.py` cell by cell (cells are marked with `# %%`) on a GPU. I used an NVIDIA A100 at the Ohio Supercomputer Center.
4. One GAN takes about 65 minutes for 10,000 iterations. Trained generators are saved as `.pt` files, so reruns skip training.

## Files
- `prepare_data.py`: data download and preparation
- `eeg_wgan.py`: models, GAN training and all experiments
- `requirements.txt`: Python packages
- `results/`: figures (power spectrum plots and topographic maps)

## Resources and acknowledgements
- Data: PhysioNet EEG Motor Movement/Imagery dataset (BCI2000)
- Authors' code, used as a reference: https://github.com/JoshParkSJ/eeg-WGAN
- Tools: PyTorch, MNE-Python, SciPy, scikit-learn
- I used Claude Code to write and debug code.
