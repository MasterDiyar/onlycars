import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class CarDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.annotations = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        img_name = self.annotations.iloc[idx, 0]
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        label_dirty = torch.tensor(float(self.annotations.iloc[idx, 1]))
        label_damaged = torch.tensor(float(self.annotations.iloc[idx, 2]))

        if self.transform:
            image = self.transform(image)

        return image, label_dirty.unsqueeze(0), label_damaged.unsqueeze(0)