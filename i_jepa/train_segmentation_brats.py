import torch
import os
import argparse
import torch.nn as nn
import yaml

from src.img_seg.datasets_brats import get_dataset, get_data_loaders
from src.img_seg.losses import DiceBCELoss
from src.img_seg.model import JepaSegmentation
from src.img_seg.engine import train, validate
from src.img_seg.utils import save_model, SaveBestModel, SaveBestModelIOU
from src.img_seg.evaluation import evaluate_on_test_set, compute_metrics, print_metrics
from src.img_seg.config import Config

from torch.optim.lr_scheduler import MultiStepLR
from torchinfo import summary

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True

parser = argparse.ArgumentParser()
parser.add_argument(
    '--epochs',
    default=10,
    help='number of epochs to train for',
    type=int
)
parser.add_argument(
    '--lr',
    default=0.0001,
    help='learning rate for optimizer',
    type=float
)
parser.add_argument(
    '--batch',
    default=4,
    help='batch size for data loader',
    type=int
)
parser.add_argument(
    '--imgsz', 
    default=[448, 448],
    type=int,
    nargs='+',
    help='width, height'
)
parser.add_argument(
    '--scheduler',
    action='store_true',
)
parser.add_argument(
    '--scheduler-epochs',
    dest='scheduler_epochs',
    default=[30],
    nargs='+',
    type=int
)

parser.add_argument(
    '--config',
    required=True,
    help='path to the dataset configuration file'
)
parser.add_argument(
    '--out-dir',
    dest='out_dir',
    default='img_seg',
    help='output sub-directory path inside the `outputs` directory'
)
args = parser.parse_args()
print(args)

if __name__ == '__main__':
    print('STARTING TRAINING')

    train_dir = Config.INPUT_DATA_DIR / "train"
    val_dir = Config.INPUT_DATA_DIR / "valid"
    test_dir = Config.INPUT_DATA_DIR / "test"

    name = Config.NAME_FOR_SAVING
    
    target_image_size = Config.TARGET_IMAGE_SIZE
    number_of_slices_per_measurement = Config.NUMBER_OF_SLICES_PER_MEASUREMENT
    weights = 'weights/IN1K-vit.h.16-448px-300e.pth.tar'
    
    # Create a directory with the model name for outputs.
    out_dir = os.path.join('outputs', args.out_dir)
    out_dir_valid_preds = os.path.join(out_dir, 'valid_preds')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_dir_valid_preds, exist_ok=True)

    # Set configurations.
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    ALL_CLASSES = config['ALL_CLASSES']
    LABEL_COLORS_LIST = config['LABEL_COLORS_LIST']
    VIZ_MAP = config['VIS_LABEL_MAP']


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU OK: {torch.cuda.get_device_name(0)}")
    else:
        print("CPU only")

    
    model = JepaSegmentation(
        fine_tune=True, num_classes=len(ALL_CLASSES), weights=weights
    )
    _ = model.to(device)
    summary(
        model, 
        (1, 3, 448, 448),
        col_names=('input_size', 'output_size', 'num_params'),
        row_settings=['var_names']
    )

    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.0001, lr=args.lr)
    # criterion = CrossEntropyLoss()
    criterion = DiceBCELoss(smooth=Config.SMOOTH, bce_weight=Config.BCE_WEIGHT, dice_weight=Config.DICE_WEIGHT)

    print('Loading datasets and dataloaders...')
    train_dataset, valid_dataset, test_dataset = get_dataset(
        train_paths = train_dir,
        valid_paths = val_dir,
        test_paths = test_dir,
        img_size=args.imgsz,
        target_image_size = target_image_size,
        number_of_slices_per_measurement = number_of_slices_per_measurement
    )

    train_dataloader, valid_dataloader, test_dataloader = get_data_loaders(
        train_dataset, 
        valid_dataset,
        test_dataset,
        args.batch
    )

    # Initialize `SaveBestModel` class.
    save_best_model = SaveBestModel()
    save_best_iou = SaveBestModelIOU()
    # LR Scheduler.
    scheduler = MultiStepLR(
        optimizer, milestones=args.scheduler_epochs, gamma=0.1
    )

    train_loss = []
    valid_loss, valid_pix_acc, valid_miou = [], [], []
    
    # Dictionary to store best model path
    best_model_path = None
    
    print('Starting epochs...')
    for epoch in range (args.epochs):
        print(f"EPOCH: {epoch + 1}")
        train_epoch_loss = train(
            model,
            train_dataloader,
            device,
            optimizer,
            criterion,
            ALL_CLASSES
        )
        # Ensure train returns a scalar loss (some implementations may return tuples)
        if isinstance(train_epoch_loss, (list, tuple)):
            train_epoch_loss = train_epoch_loss[0]
            
        valid_epoch_loss, valid_epoch_pixacc, valid_epoch_miou = validate(
            model,
            valid_dataloader,
            device,
            criterion,
            ALL_CLASSES,
            LABEL_COLORS_LIST,
            epoch,
            save_dir=out_dir_valid_preds,
            viz_map=VIZ_MAP
        )
        train_loss.append(train_epoch_loss)
        valid_loss.append(valid_epoch_loss)
        valid_pix_acc.append(valid_epoch_pixacc)
        valid_miou.append(valid_epoch_miou)

        save_best_model(
            valid_epoch_loss, epoch, model, out_dir, name=f'model_loss_{name}'
        )
        
        # Update best model path
        best_model_path = os.path.join(out_dir, f'best_model_loss_{name}.pth')

        print(
            f"Train Epoch Loss: {train_epoch_loss:.4f},",
        )
        print(
            f"Valid Epoch Loss: {valid_epoch_loss:.4f},", 
            f"Valid Epoch PixAcc: {valid_epoch_pixacc:.4f}",
            f"Valid Epoch mIOU: {valid_epoch_miou:4f}"
        )

        if args.scheduler:
            scheduler.step()
        last_lr = scheduler.get_last_lr()
        print(f"LR for next epoch: {last_lr}")
        
        print('-' * 50)

    # Save final model.
    save_model(args.epochs, model, optimizer, criterion, out_dir, name=f'final_model_{name}')


    print('TRAINING COMPLETE')
    
    # Evaluate on test set
    print('\n' + '='*50)
    print('EVALUATING ON TEST SET')
    print('='*50)

    if best_model_path is not None and os.path.exists(best_model_path):
        results = evaluate_on_test_set(
            model=model,
            test_dataloader=test_dataloader,
            device=device,
            best_model_path=best_model_path
        )
        
        pixel_tp, pixel_tn, pixel_fp, pixel_fn = results['pixel']
        print_metrics('PIXEL-LEVEL METRICS', pixel_tp, pixel_tn, pixel_fp, pixel_fn)
    else:
        print('No best model found. Skipping evaluation.')
    
    print('\nALL TASKS COMPLETED')