import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils import data
class XORDATASET(data.Dataset):
    def __init__(self, size, std = 0.01):
        super().__init__()
        self.size = size
        self.std = std
        self.generate_data()


    def generate_data(self):
        data = torch.randint(low = 0, high = 2, size = (self.size, 2), dtype = torch.float32)
        label = (data.sum(dim = 1) == 1).to(torch.long)
        data += self.std * torch.randn(data.shape)

        self.data = data
        self.label = label

    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        data_point = self.data[idx]
        label_point = self.label[idx]
        return data_point, label_point


def get_dataset(size=1000):
    return XORDATASET(size=size)


def get_loader(dataset, batch_size=128, shuffle=True):
    return data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    ds = get_dataset(1000)
    print("the value of 0 dataset:", ds[0])
    print("the len of the dataset:", len(ds))