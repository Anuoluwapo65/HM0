import torch
from tqdm import tqdm
import torch.utils.data as data
import torch.nn as nn    
import torch.nn.functional  as F     
import torch.optim as optim   
from torch.utils.data import DataLoader, Dataset 
from dataset import get_dataset, get_loader
from model import model
from model import device
from model import set_seed

set_seed(0)
train_set = get_dataset(size=500)
train_loader = get_loader(train_set, batch_size=128, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
loss_module = nn.BCEWithLogitsLoss()
CHECKPOINT_PATH = "model.tar"

### training loop ########

def train_model(model, dataloader, optimizer, loss_module, num_epochs=100, checkpoint_path=CHECKPOINT_PATH):
    model.train() ## setting our model to training mode
    for epoch in tqdm(range(num_epochs)):
        for batch_idx, (data_point, label_point) in enumerate(dataloader):
            data_point = data_point.to(device)
            label_point = label_point.to(device)

            optimizer.zero_grad()
            pred = model(data_point)
            pred = pred.squeeze(dim =1)
            loss = loss_module(pred, label_point.float())
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}, loss: {loss.item():.4f}")

    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved trained weights to {checkpoint_path}")




if __name__ == "__main__":
    train_model(model, train_loader, optimizer, loss_module)

