# Classifying Motor Movement and Imagery from EEG Brain Signals (Group 11)

## File Descriptions
- `README.md`: Overview of the repository and one-line descriptions of all files in `project/`.
- `requirements.txt`: Python package dependencies required to run the preprocessing, modeling, and evaluation scripts.
- `project.ipynb`: Self-contained Jupyter Notebook that loads sample EEG epochs and pre-trained model weights to demonstrate movement classification in under one minute.
- `project.html`: Exported HTML rendering of `project.ipynb` displaying all executed code cells and outputs.
- `sample_data/`: Small sample of preprocessed EEG epochs and saved model weights (under 5 MB total) used by `project.ipynb`.
- `src/preprocessing.py`: Loads 64-channel EEG `.edf` recordings, applies an 8–30 Hz bandpass filter, slices balanced 4-second epochs, and generates 5-fold `GroupKFold` splits.
- `src/feature_extraction.py`: Extracts log10 mu (8–13 Hz) and beta (13–30 Hz) Welch bandpower features and fits 4-component Common Spatial Patterns (CSP) inside each training fold.
- `src/models.py`: Trains and evaluates the classic machine learning baselines (RBF Support Vector Machine and 100-tree Random Forest) on the extracted features.
- `src/cnn.py`: Applies Common Average Reference and Euclidean Alignment per subject and trains the 1D-CNN (`EEGNet1D`) model in PyTorch across 5-fold cross-validation.
- `src/evaluation.py`: Computes out-of-fold accuracy, macro F1-score, and physical vs. imagined accuracy breakdowns, and generates the evaluation plots.
- `project.ipynb`: Demonstration Jupyter Notebook showing sample inference and summary results.
