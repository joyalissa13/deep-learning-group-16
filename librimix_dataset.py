"""Load Libri2Mix examples and combine them into padded training batches."""
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import Dataset

from torch.nn.functional import pad

class LibriMixDataset(Dataset):
    """Load a mixture and its two reference tracks from a Libri2Mix split."""
    def __init__(self, root, split):
        self.split_dir = Path(root) / split
        self.mixtures = sorted((self.split_dir / "mix_clean").glob("*.wav"))

        if not self.mixtures:
            raise FileNotFoundError(f"No WAV-Files in {self.split_dir / 'mix_clean'}")

    def __len__(self):
        return len(self.mixtures)

    def __getitem__(self, index):
        mixture_path = self.mixtures[index]
        filename = mixture_path.name

        mixture, _ = sf.read(mixture_path, dtype="float32")
        s1, _ = sf.read(self.split_dir / "s1" / filename, dtype="float32")
        s2, _ = sf.read(self.split_dir / "s2" / filename, dtype="float32")

        return {
            "mixture": torch.from_numpy(mixture),
            "sources": torch.stack([torch.from_numpy(s1), torch.from_numpy(s2)]),
            "id": mixture_path.stem,
        }
        
def make_librimix_batch(examples):
    """Combines multiple audio examples into a batch. 
    
    Recordings with different sample sizes get padded with zeros to match the longest recording in the batch.
    """
    lengths = [example["mixture"].shape[-1] for example in examples]
    max_length = max(lengths)

    mixtures = []
    sources = []
    for example, length in zip(examples, lengths):
        padding = max_length - length
        mixtures.append(pad(example["mixture"], (0, padding)))
        sources.append(pad(example["sources"], (0, padding)))

    return {
        "mixture": torch.stack(mixtures),
        "sources": torch.stack(sources),
        "lengths": torch.tensor(lengths),
        "id": [example["id"] for example in examples],
    }