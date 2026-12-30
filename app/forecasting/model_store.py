"""Save, list and load fitted pattern models (plain JSON, so loading cannot run code)."""
import datetime
import json
import os


def save_model(folder, checkpoint):
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{checkpoint['symbol']}_{checkpoint['output']}_{stamp}.json"
    path = os.path.join(folder, name)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(checkpoint, fh)
    os.replace(path + ".tmp", path)
    return name


def list_models(folder):
    """File names, newest first."""
    if not os.path.isdir(folder):
        return []
    names = [n for n in os.listdir(folder) if n.endswith(".json")]
    return sorted(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)), reverse=True)


def load_model(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as fh:
        return json.load(fh)