import torch

def save_model(model, model_name, path):
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / f"{model_name}.pt")

def load_model():
    ...