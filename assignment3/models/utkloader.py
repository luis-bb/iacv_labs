import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

#DEFS
UTK_DIR = "./data/UTKFace" if os.path.exists("./data/UTKFace") else "../data/UTKFace"
SPLIT_SEED = 42


def load_utk_samples(image_dir):
    samples=[]
    for filepath in sorted(os.listdir(image_dir)):
        parts = filepath.split(".")[0].split("_")
        if len(parts) < 4:
            continue
        try:
            age, gender, race = map(int, parts[:3])
            if race not in [0, 1, 2, 3, 4] or gender not in [0, 1]:
                continue
            samples.append((filepath, age, gender, race))
        except ValueError:
            continue

    return samples

class UTKFaceDataset(Dataset):
    def __init__(self, samples, root_dir, transform=None):
        print(f"CREATED DATASET WITH {root_dir}")
        self.root_dir = root_dir
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, age, gender, race = self.samples[idx]
        filepath = os.path.join(self.root_dir, filename)
        image = Image.open(filepath).convert("RGB")
        
        if self.transform:
            image = self.transform(image)

        return image, {

                "age": torch.tensor(age, dtype=torch.float),
                "gender": torch.tensor(gender, dtype=torch.long),
                "race": torch.tensor(race, dtype=torch.long)
                }



def utk_loader(root_dir=UTK_DIR, transf=None, test_size=0.2, batch_size=32, split_seed=SPLIT_SEED):
    all_samples = load_utk_samples(root_dir)
    train_samples, test_samples = train_test_split(
        all_samples, test_size=test_size, random_state=split_seed
    )

    train_dataset = UTKFaceDataset(train_samples, root_dir, transform=transf)
    test_dataset = UTKFaceDataset(test_samples, root_dir, transform=transf)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train size: {len(train_dataset)}")
    print(f"Test  size: {len(test_dataset)}")
    return train_dataset, train_loader, test_dataset, test_loader
