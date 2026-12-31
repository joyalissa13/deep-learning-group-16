"""Download and unpack the shared Libri2Mix dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DRIVE_FILE_ID = "1EB-S5M1vFv4_cmieI66YS127wPThR7ke"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_LAYOUT = Path("wav8k") / "min"
EXPECTED_COUNTS = {"train-100": 13_900, "dev": 3_000, "test": 3_000}

def check_dataset(root: Path) -> None:
    """Check mixture counts and matching filenames in each split."""
    for split, expected_count in EXPECTED_COUNTS.items():
        names = {
            folder: {file.name for file in (root / split / folder).glob("*.wav")}
            for folder in ("mix_clean", "s1", "s2")
        }
        mixture_names = names["mix_clean"]
        if len(mixture_names) != expected_count:
            raise ValueError(
                f"{split}: found {len(mixture_names):,} mixtures, expected {expected_count:,}."
            )

        if names["s1"] != mixture_names or names["s2"] != mixture_names:
            raise ValueError(f"{split}: filenames in s1/s2 do not match mix_clean.")

def download_librimix(data_dir: str | Path = DATA_DIR) -> Path:
    """Install Libri2Mix and return the path containing train-100, dev and test."""
    data_dir = Path(data_dir).resolve()
    install_dir = data_dir / "Libri2Mix"
    dataset_root = install_dir / DATASET_LAYOUT

    if install_dir.exists():
        try:
            check_dataset(dataset_root)
        except ValueError as error:
            raise ValueError(
                f"Existing dataset is incomplete at {install_dir}. "
                f"Move that folder before retrying. {error}"
            ) from error

        print(f"Libri2Mix is already ready at {dataset_root}")
        return dataset_root

    import gdown

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="librimix-", dir=data_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        archive_path = staging_dir / "Libri2Mix.zip"

        print("Downloading Libri2Mix.zip from Google Drive...", flush=True)
        downloaded_path = gdown.download(id=DRIVE_FILE_ID, output=str(archive_path))
        if downloaded_path is None or not archive_path.is_file():
            raise RuntimeError(
                "Could not download Libri2Mix.zip from Google Drive. Check the link permissions."
            )

        extracted_dir = staging_dir / "unpacked"
        print(f"Extracting {archive_path.name}...", flush=True)
        with ZipFile(archive_path) as zip_file:
            zip_file.extractall(extracted_dir)

        extracted_dataset_dir = extracted_dir / "Libri2Mix"
        if not extracted_dataset_dir.is_dir():
            extracted_dataset_dir = extracted_dir

        check_dataset(extracted_dataset_dir / DATASET_LAYOUT)
        extracted_dataset_dir.rename(install_dir)

    print(f"Libri2Mix is ready at {dataset_root}")
    return dataset_root

if __name__ == "__main__":
    download_librimix()