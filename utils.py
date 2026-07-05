import os

import scipy.io
import torch
from torch.utils.data import Dataset
from PIL import Image


class StanfordCarsCustom(Dataset):
    """Custom Stanford Cars dataset loader from .mat annotations."""

    def __init__(self, img_dir, anno_file, transform=None, num_classes=196):
        self.img_dir = img_dir
        self.mat = scipy.io.loadmat(anno_file)
        self.annotations = self.mat['annotations'][0]
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        fname = self.annotations[idx][-1][0]

        try:
            label = int(self.annotations[idx][-2][0][0]) - 1
        except Exception:
            label = 0

        if label < 0 or label >= self.num_classes:
            label = 0

        img_path = os.path.join(self.img_dir, fname)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)
        return image, label