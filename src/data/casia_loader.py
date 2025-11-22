import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class CASIA_SURF_Dataset(Dataset):
    def __init__(self, root_dir, split='train'):
        self.root = root_dir
        self.split = split
        list_file = os.path.join(root_dir, f"{split}_list.csv")
        if not os.path.exists(list_file):
            raise FileNotFoundError(list_file)
        with open(list_file) as f:
            self.samples = [l.strip().split(',') for l in f if l.strip()]
        self.transform = T.Compose([T.Resize((112, 112)), T.ToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(os.path.join(self.root, path)).convert("RGB")
        return self.transform(img), int(label)
