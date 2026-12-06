from pathlib import Path
import yaml

I_JEPA_DIR = Path(__file__).resolve().parent.parent.parent


with open(I_JEPA_DIR / "config.yaml", "r", encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)

class Config:
    INPUT_DATA_DIR = I_JEPA_DIR / _cfg["paths"]["data_dir"]

    # Model and training parameters
    SMOOTH = _cfg["model"]["loss"]["smooth"]
    BCE_WEIGHT = 1 -_cfg["model"]["loss"]["dice_weight"]
    DICE_WEIGHT = _cfg["model"]["loss"]["dice_weight"]

    NUM_WORKERS = _cfg["model"]["num_workers"]

    NAME_FOR_SAVING = _cfg["model"]["name_for_saving"]
    TARGET_IMAGE_SIZE = _cfg["model"]["target_image_size"]
    NUMBER_OF_SLICES_PER_MEASUREMENT = _cfg["model"]["number_of_slices_per_measurement"]