import torch
from torch.utils.tensorboard import SummaryWriter
from model import model,device
from train import optimizer, loss_module
from tqdm import tqdm
from model import NeuralNetwork
from dataset import get_dataset, get_loader
from utils import visualization_decision


def train_with_logger(model, optimizer, data_loader, loss_module, val_dataset, num_epochs = 100, logging_dir = ".log/experiment_1"):
    writer = SummaryWriter(logging_dir)
    model_plotted = False

    for epoch in tqdm(range(num_epochs)):
        for batch_idx,(data_point, label_point) in enumerate(data_loader):
            data_point = data_point.to(device)
            label_point = label_point.to(device)

            if model_plotted == False:
                writer.add_graph(model, data_point)
                model_plotted = True




            pred  = model(data_point)
            pred = pred.squeeze(dim = 1)
            loss = loss_module(pred, label_point.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss  = loss.item()

            epoch_loss /= len(data_loader)
            writer.add_scalar("training_loss",
                              epoch_loss,
                              global_step = epoch + 1)
            


        
            
            if (epoch + 1) % 100 == 0:
                fig = visualization_decision(model, val_dataset.data, val_dataset.label)
                writer.add_figure("decision_boundary",
                                  fig,
                                  global_step = epoch + 1)
        
        
    writer.close()



if __name__ == "__main__":
 model = NeuralNetwork(input_dim=2, hidden_dim=4, output_dim=1).to(device)
 optimizer = torch.optim.Adam(model.parameters(),lr = 0.05)
 dataset = get_dataset(size = 500)
 data_loader = get_loader(dataset, batch_size = 128, shuffle = True)
 train = train_with_logger(model, optimizer, data_loader, loss_module, val_dataset = dataset)




    










