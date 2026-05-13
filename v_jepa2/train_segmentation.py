import torch
import torch.nn as nn

from monai.losses import DiceLoss

from src.video_seg.config import Config
from src.video_seg.datasets import get_dataset, get_data_loaders
from src.video_seg.model import JepaSegmentation
from src.video_seg.utils import SaveBestModel, save_model, DiceBCELoss
from src.video_seg.engine import train, validate 
from src.video_seg.evaluation import evaluate_on_test_set, compute_metrics, print_metrics
from src.video_seg.data_prep import split_dataset_by_csv, convert_split_vjepa

if __name__ == "__main__":
    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU OK: {torch.cuda.get_device_name(0)}")
    else:
        print("CPU only")

    # check if row_data directory exists, if not - print a message and exit
    if not Config.UNSORTED_DATA_DIR.exists():
        print(f"Unsorted data directory not found: {Config.UNSORTED_DATA_DIR}")
        print("Please make sure the unsorted data is prepared and placed in the correct directory.")
        exit(1)
    # check if Config.DATA_DIR exists, if not - create it
    if not Config.DATA_DIR.exists():
        print("Creating data directory...")
        Config.DATA_DIR.mkdir(parents=True, exist_ok=True)


    # check if output directory exists, if not - create it
    print("Checking if train/valid/test directories exist...")
    if not (Config.DATA_DIR / "train").exists() or not (Config.DATA_DIR / "valid").exists() or not (Config.DATA_DIR / "test").exists():
        print("Directories not found. Creating train/valid/test splits...")
        split_dataset_by_csv(
            csv_path=Config.CSV_PATH,
            source_dir=Config.UNSORTED_DATA_DIR,
            target_base=Config.DATA_DIR,
            copy=False
        )
        convert_split_vjepa(
            input_dir=Config.DATA_DIR / "train",
            split_dir=Config.DATA_DIR / "train",
            stride=Config.STRIDE,
            chunk_size=Config.CHUNK_SIZE
        )
        convert_split_vjepa(
            input_dir=Config.DATA_DIR / "valid",
            split_dir=Config.DATA_DIR / "valid",
            stride=Config.STRIDE,
            chunk_size=Config.CHUNK_SIZE
        )
        convert_split_vjepa(
            input_dir=Config.DATA_DIR / "test",
            split_dir=Config.DATA_DIR / "test",
            stride=Config.STRIDE,
            chunk_size=Config.CHUNK_SIZE
        )



    print('STARTING TRAINING')

    train_dir = Config.DATA_DIR / "train"
    val_dir = Config.DATA_DIR / "valid"
    test_dir = Config.DATA_DIR / "test"


    number_of_slices_per_measurement = Config.NUMBER_OF_SLICES_PER_MEASUREMENT
    chunk_size = Config.CHUNK_SIZE
    stride = Config.STRIDE
    img_size = Config.IMG_SIZE
    batch_size = Config.BATCH_SIZE
    num_epochs = Config.NUM_EPOCHS
    ALL_CLASSES = Config.ALL_CLASSES

    train_dataset, valid_dataset, test_dataset = get_dataset(
            train_paths = train_dir,
            valid_paths = val_dir,
            test_paths = test_dir,
            img_size= img_size,
            number_of_slices_per_measurement = number_of_slices_per_measurement,
            chunk_size = chunk_size,
            stride = stride
        )

    train_dataloader, valid_dataloader, test_dataloader = get_data_loaders(
            train_dataset, 
            valid_dataset,
            test_dataset,
            batch_size
        )

    


    model = JepaSegmentation(num_classes=Config.NUM_CLASSES, freeze_backbone=True, checkpoint_dir=Config.OUTPUT_DIR)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    # criterion = nn.CrossEntropyLoss()
    # criterion = DiceLoss(
    #     softmax=True,   # softmax=True if we have more than 2 classes, sigmoid=True if we have binary segmentation
    #     batch=True,    # important for 3D segmentation, otherwise it will compute dice loss for each slice separately
    #     to_onehot_y=True, # convert target to one-hot encoding, important for multi-class segmentation
    #     smooth_nr=1e-5, 
    #     smooth_dr=1e-5
    # )
    criterion = DiceBCELoss(dice_weight=Config.DICE_WEIGHT, bce_weight=Config.BCE_WEIGHT)

    
    # LR Scheduler.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5) # mode='max'  if we use mIOU or acc , if we use loss -> mode='min'
    # scheduler = MultiStepLR(
    #     optimizer, milestones=args.scheduler_epochs, gamma=0.1
    # )

    
    best_metric = float('inf') # -float('inf') if we use mIOU or acc , if we use loss -> float('inf')
 
    # Initialize `SaveBestModel` class.
    save_best_model = SaveBestModel()



    for epoch in range(num_epochs):
        # === Тренування ===
        train_loss = train(model, train_dataloader, device, optimizer, criterion, ALL_CLASSES)
        
        # === Валідація ===
        valid_loss, valid_pix_acc, valid_miou = validate(model, valid_dataloader, device, criterion, ALL_CLASSES)

        
        # Оновлюємо scheduler
        if scheduler is not None:
            scheduler.step(valid_loss)
        
        # Зберігаємо на кожній епосі + найкращу модель
        is_best = valid_loss < best_metric
        if is_best:
            best_metric = valid_loss
        print(f" Epoch: {epoch+1} | Valid Loss: {valid_loss:.4f}")
        save_best_model(
            current_valid_loss=valid_loss,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            out_dir=Config.OUTPUT_DIR, 
            name=Config.NAME_FOR_SAVING
        )
    save_model(
        epochs=num_epochs,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        out_dir=Config.OUTPUT_DIR,
        name=f'final_{Config.NAME_FOR_SAVING}'
    )
    print('TRAINING COMPLETE')
    




    # ==========================================
    # ТЕСТУВАННЯ НА ТЕСТОВІЙ ВИБІРЦІ
    # ==========================================
    print('-' * 40)
    print('STARTING AUTOMATIC TESTING ON TEST SET')
    
    
    
    # 2. Завантажуємо найкращу модель (яку ми щойно натренували)
    best_model_path = Config.OUTPUT_DIR / f"best_{Config.NAME_FOR_SAVING}.pth"
    print(f"Loading best model from: {best_model_path}")
    
    model = JepaSegmentation(num_classes=Config.NUM_CLASSES, freeze_backbone=True, checkpoint_dir=Config.OUTPUT_DIR)
    model = model.to(device)
    
    results = evaluate_on_test_set(
        model=model,
        test_dataloader=test_dataloader,
        device=device,
        best_model_path=best_model_path,
        threshold=2
    )

    # Compute metrics for pixel and frame levels
    pixel_metrics = compute_metrics(*results["pixel"])
    frame_metrics = compute_metrics(*results["frame"])

    print("Pixel Level Metrics:")
    print_metrics("Pixel Level Metrics:", *results["pixel"])

    print("Frame Level Metrics:")
    print_metrics("Frame Level Metrics:", *results["frame"])