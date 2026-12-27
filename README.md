# deep-learning-group-16
Speech Separation

## Dataset

We use Libri2Mix at 8 kHz in `min` mode with clean two-speaker mixtures (`mix_clean`).

1. Download `Libri2Mix.zip` from the [here](https://drive.google.com/file/d/1EB-S5M1vFv4_cmieI66YS127wPThR7ke/view?usp=drive_link).
2. Extract the archive into `data/` in the project root. The dataset path should be `data/Libri2Mix/wav8k/min/`.

Each example has the same WAV filename in `mix_clean`, `s1`, and `s2`. `mix_clean` contains the model input, and `s1` and `s2` contain the two reference voices.

Open `librimix_preview.ipynb` to listen to an example and check the dataset.

## DataLoader example

Run this example from the repository root:

```python
from torch.utils.data import DataLoader
from librimix_dataset import LibriMixDataset, make_librimix_batch

train_dataset = LibriMixDataset("data/Libri2Mix/wav8k/min", split="train-100")
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=make_librimix_batch,
)

batch = next(iter(train_loader))
print(batch["mixture"].shape)  # [batch, samples]
print(batch["sources"].shape)  # [batch, 2, samples]
```