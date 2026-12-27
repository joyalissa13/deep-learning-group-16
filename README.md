# deep-learning-group-16
Speech Separation

## Dataset

We use Libri2Mix at 8 kHz in `min` mode with clean two-speaker mixtures (`mix_clean`).

1. Download `Libri2Mix.zip` from the TODO.
2. Extract the archive into `data/` in the project root. The dataset path should be `data/Libri2Mix/wav8k/min/`.

Each example has the same WAV filename in `mix_clean`, `s1`, and `s2`. `mix_clean` contains the model input, and `s1` and `s2` contain the two reference voices.

Open `librimix_preview.ipynb` to listen to an example and check the dataset.