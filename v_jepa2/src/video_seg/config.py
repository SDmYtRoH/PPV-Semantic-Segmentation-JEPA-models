from pathlib import Path
import yaml

V_JEPA_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = V_JEPA_DIR.parent

with open(V_JEPA_DIR / "config.yaml", "r", encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)

class Config:
    V_JEPA_DIR = V_JEPA_DIR
    PROJECT_ROOT = PROJECT_ROOT

    DATA_DIR = PROJECT_ROOT / _cfg["paths"]["data_dir"]

    BATCH_SIZE = int(_cfg["model"]["batch_size"])
    NUM_EPOCHS = int(_cfg["model"]["num_epochs"])
    LEARNING_RATE = float(_cfg["model"]["learning_rate"])
    WEIGHT_DECAY = float(_cfg["model"]["weight_decay"])
    NUMBER_OF_WORKERS = int(_cfg["model"]["number_of_workers"])
    OUTPUT_DIR = V_JEPA_DIR / _cfg["paths"]["output_dir"]
    NUMBER_OF_SLICES_PER_MEASUREMENT = int(_cfg["model"]["number_of_slices_per_measurement"])
    CHUNK_SIZE = int(_cfg["model"]["chunk_size"])
    STRIDE = int(_cfg["model"]["stride"])
    IMG_SIZE = [int(x) for x in _cfg["model"]["img_size"]]
    ALL_CLASSES = _cfg["model"]["all_classes"]
    NUM_CLASSES = len(ALL_CLASSES)
    NAME_FOR_SAVING = _cfg["model"]["name_for_saving"]

    DICE_WEIGHT = float(_cfg["model"]["dice_weight"])
    BCE_WEIGHT = float(_cfg["model"]["bce_weight"])

    UNSORTED_DATA_DIR = PROJECT_ROOT / _cfg["paths"]["unsorted_data_dir"]
    CSV_PATH = PROJECT_ROOT / _cfg["paths"]["csv_path"]

    MODEL_NAME = _cfg["model"]["model_name_from_hugging_face"]