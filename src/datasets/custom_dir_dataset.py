from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    """Read utterance IDs and UTF-8 transcriptions from a testing directory."""

    def __init__(self, dataset_dir):
        directory = Path(dataset_dir) / "transcriptions"
        self.paths = sorted(directory.glob("*.txt"))
        if not self.paths:
            raise ValueError(f"No transcriptions found in {directory}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        return path.stem, path.read_text(encoding="utf-8").strip()
