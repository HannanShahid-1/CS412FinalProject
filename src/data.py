import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from src import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_split(split):
    df = pd.read_csv(config.SPLIT_CSV)
    return df[df["split"] == split].reset_index(drop=True)


def class_counts(df):
    return [int((df["label"] == c).sum()) for c in range(config.NUM_CLASSES)]


def train_transform():
    return v2.Compose([
        v2.RandomResizedCrop(config.IMG_SIZE, scale=(0.5, 1.0)),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform():
    return v2.Compose([
        v2.CenterCrop(config.IMG_SIZE),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class LeafDataset(Dataset):
    def __init__(self, df, transform):
        self.image_ids = df["image_id"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        image = Image.open(config.RESIZED_DIR / self.image_ids[i]).convert("RGB")
        return self.transform(image), self.labels[i]


def make_train_loader(method, batch_size, workers, seed):
    df = load_split("train")
    dataset = LeafDataset(df, train_transform())
    generator = torch.Generator().manual_seed(seed)

    sampler = None
    if method == "oversample":
        # weight each image by 1 / its class size so classes come up equally
        counts = class_counts(df)
        weights = torch.tensor([1.0 / counts[label] for label in df["label"]],
                               dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(df),
                                        replacement=True, generator=generator)

    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=sampler is None,
        num_workers=workers, pin_memory=True, drop_last=True,
        persistent_workers=workers > 0, generator=generator,
    )


def make_eval_loader(split, batch_size, workers):
    dataset = LeafDataset(load_split(split), eval_transform())
    workers = min(workers, 4)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)
