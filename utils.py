import matplotlib
import matplotlib.pyplot as plt    
from matplotlib.colors import to_rgba
import seaborn  as sns 
import torch 
from dataset import get_dataset
from model import device
from model import model


def visualize(label, data):
    if isinstance(label, torch.Tensor):
        label = label.cpu().numpy()
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    data_0 = data[label == 0]
    data_1 = data[label == 1]

    class_0_color = to_rgba("tab:blue", alpha=0.8)
    class_1_color = to_rgba("tab:orange", alpha=0.8)

    plt.figure(figsize =(8, 8))
    plt.scatter(data_0[:, 0], data_0[:, 1], color=class_0_color, edgecolor="k", label="class_0")
    plt.scatter(data_1[:, 0], data_1[:, 1], color=class_1_color, edgecolor="k", label="class_1")
    plt.title("XOR dataset")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.legend()
    plt.show()
    




if __name__ == "__main__":
    dataset = get_dataset(size=1000)
    data = dataset.data
    label = dataset.label
    visualize(label, data)





@torch.no_grad()
def visualization_decision(model, data, label):
    if isinstance(label, torch.Tensor):
        label = label.cpu().numpy()
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    data_0 = data[label == 0]
    data_1 = data[label == 1]

    class_0_color = to_rgba("tab:blue", alpha=0.8)
    class_1_color = to_rgba("tab:orange", alpha=0.8)

    fig = plt.figure(figsize=(8, 8), dpi=100)
    plt.scatter(data_0[:, 0], data_0[:, 1], color=class_0_color, edgecolor="k", label="class_0")
    plt.scatter(data_1[:, 0], data_1[:, 1], color=class_1_color, edgecolor="k", label="class_1")
    plt.title("XORDATASET")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.legend()
    plt.show()


    model.to(device)
    
    C0 = torch.Tensor(to_rgba("C0")).to(device)
    C1 = torch.Tensor(to_rgba("C1")).to(device)
    x1 = torch.arange(-0.5, 1.5, step = 0.01, device = device)
    x2 = torch.arange(-0.5, 1.5, step = 0.01, device = device)
    xx1, xx2 = torch.meshgrid(x1, x2, indexing = "ij")
    output = torch.stack([xx1,xx2], dim = -1, out = None)
    pred = model(output)
    pred = torch.sigmoid(pred)
    input_image = (1 - pred) * C0[None, None, :] + pred * C1[None, None, :]
    input_image = torch.clamp(input_image, 0.0, 1.0)
    input_image = input_image.cpu().numpy()
    fig = plt.figure(figsize=(8, 8), dpi=100)
    plt.imshow(input_image, extent=(-0.7, 1.5, -0.5, 1.5), origin="lower")
    plt.scatter(data_0[:, 0], data_0[:, 1], color=class_0_color, edgecolor="k", label="class_0")
    plt.scatter(data_1[:, 0], data_1[:, 1], color=class_1_color, edgecolor="k", label="class_1")
    plt.title("decision boundary")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.legend()
    plt.grid(False)
    plt.show()
    return fig

   
if __name__ == "__main__":
    dataset = get_dataset(size=1000)
    data = dataset.data
    label = dataset.label
    visualization_decision(model, data, label)
