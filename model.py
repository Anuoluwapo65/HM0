import os
import sys
import json
import time


######
import torch
import torch.nn as nn    
import torch.nn.functional as F     
import  torch.optim as optim
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=0):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(0)
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
print("using this device", device)


######
import numpy as np          
import matplotlib.pyplot as plt
#from matplotlib_inline.backend_inline import set_matplotlib_formats
#set_matplotlib_formats("pdf", "svg")
import tqdm.notebook as tqdm
import seaborn  as sns    
sns.set_theme()

class NeuralNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.act_fn = nn.Tanh()
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x  = self.linear1(x)
        x  = self.act_fn(x)
        x  = self.linear2(x)
        return x
    
   

   
    
    
    
model = NeuralNetwork(input_dim = 2, hidden_dim = 4, output_dim = 1)
for name, param in model.named_parameters():
    print(name, param.shape)

model.to(device)
