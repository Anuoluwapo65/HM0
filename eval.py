import torch
import torch.nn  as nn    
import torch.nn.functional as F     
from model import device   
from model import NeuralNetwork
from model import set_seed
from dataset import get_dataset, get_loader

CHECKPOINT_PATH = "model.tar"
set_seed(0)

state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
new_model = NeuralNetwork(input_dim=2, hidden_dim=4, output_dim=1)
new_model.load_state_dict(state_dict)
new_model.to(device)

test_dataset = get_dataset(size=300)
test_loader = get_loader(test_dataset, batch_size=128, shuffle=False)

def eval_model(model, dataloader):
    model.eval()  # evaluating our model parameters
    correct = 0
    total = 0
    with torch.no_grad():
        for data_point, data_label in dataloader:
            data_point = data_point.to(device)
            data_label = data_label.to(device)

            pred = model(data_point)
            pred = pred.squeeze(dim =1)
            pred = torch.sigmoid(pred)

            pred_label = (pred >= 0.5).long()

            correct += (pred_label == data_label).sum()
            total += data_label.shape[0]

    accuracy = correct / total
    print(f"the accuracy of the model is {100.0*accuracy:.4f}")



if __name__ == "__main__":
    eval_model(new_model, test_loader)
    
