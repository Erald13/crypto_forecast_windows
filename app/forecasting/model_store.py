"""Save, list and load trained PatchTST models."""
import datetime
import os

import torch


def save_model(folder, checkpoint):
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{checkpoint['symbol']}_{checkpoint['output']}_{stamp}.pt"
    path = os.path.join(folder, name)
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)
    return name


def list_models(folder):
    """File names, newest first."""
    if not os.path.isdir(folder):
        return []
    names = [n for n in os.listdir(folder) if n.endswith(".pt")]
    return sorted(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)), reverse=True)


def load_model(folder, name):
    # weights_only refuses files that try to run code while loading
    return torch.load(os.path.join(folder, name), map_location="cpu", weights_only=True)