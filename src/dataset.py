import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class MedicalImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        transform=None,
        ext: str = ".jpg",
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.ext = ext
        self.has_labels = "diagnosis" in self.df.columns

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        filename = str(row["id_code"])
        if not os.path.splitext(filename)[1]:
            filename = f"{filename}{self.ext}"

        path = os.path.join(self.img_dir, filename)
        with Image.open(path) as f:
            img = np.array(f.convert("RGB"))

        if self.transform is not None:
            img = self.transform(image=img)["image"]
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        label = int(row["diagnosis"]) if self.has_labels else -1
        return img, label

