import torch, torch.nn as nn, argparse
from torch.utils.data import DataLoader
from anti_spoof.spoof_model import SimplePAD
from data.casia_loader import CASIA_SURF_Dataset

def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimplePAD().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss()
    dataset = CASIA_SURF_Dataset(args.data_dir, 'train')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    for epoch in range(args.epochs):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = lossfn(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"Epoch {epoch+1} done")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    train(p.parse_args())
