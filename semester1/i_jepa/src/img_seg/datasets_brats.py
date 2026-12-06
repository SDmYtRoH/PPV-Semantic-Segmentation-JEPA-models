import torch
import numpy as np
import os
import nibabel as nib
import albumentations as A

from torch.utils.data import Dataset, DataLoader

from src.img_seg.config import Config

def preprocess_image(image):
    image = image.copy()  # (H, W)

    # add the channel and copy 3 times
    image = np.repeat(image[:, :, None], 3, axis=2)  # (H, W, 3)

    # To C, H, W.
    image = image.transpose(2, 0, 1)

    return image

def normalize( data):
    data =  data.copy()
    brain_mask = data > 0

    # check whether there is any valid data (i.e., the brain_mask is not empty)
    if brain_mask.any():
        mean = data[brain_mask].mean()
        std = data[brain_mask].std()
        data[brain_mask] = (data[brain_mask] - mean) / (std + 1e-8)
    return data

# TODO: Batchwise rescaling with different image ratios.
def train_transforms(img_size):
    """
    Transforms/augmentations for training images and masks.

    :param img_size: Integer, for image resize.
    """
    train_image_transform = A.Compose([
        A.LongestMaxSize(img_size[1]),

        A.PadIfNeeded(
            min_height=img_size[1],
            min_width=img_size[0],
            border_mode=0,
            fill=0,
            fill_mask = 0
        ),

        # A.RandomBrightnessContrast(p=0.2),
    ], is_check_shapes=False)

    return train_image_transform

# TODO: Batchwise rescaling with different image ratios.
def valid_transforms(img_size):
    """
    Transforms/augmentations for validation images and masks.

    :param img_size: Integer, for image resize.
    """
    valid_image_transform = A.Compose([
        A.LongestMaxSize(img_size[1]),

        A.PadIfNeeded(
            min_height=img_size[1],
            min_width=img_size[0],
            border_mode=0,
            fill=0,
            fill_mask = 0
        ),
    ], is_check_shapes=False)
    return valid_image_transform


class SegmentationDataset(Dataset):
    def __init__(
        self, 
        paths, 
        tfms, 
        target_image_size,
        number_of_slices_per_measurement
    ):
            
        self.paths = paths
        self.samples = sorted(os.listdir(paths))
        self.tfms = tfms
        self.target_image_size = target_image_size
        self.number_of_slices_per_measurement = number_of_slices_per_measurement
        
        self.slices = []

        for file_name in self.samples:
            for frame in range (0, number_of_slices_per_measurement):
                # create path to our measurement 
                path_to_measurement = os.path.join(file_name, file_name)
                measurement_data_path = os.path.join(self.paths, f"{path_to_measurement}-{frame}-t2f.npy")
                measurement_mask_path = os.path.join(self.paths, f"{path_to_measurement}-{frame}-seg.npy")
                self.slices.append((measurement_data_path, measurement_mask_path))
        
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, index):
        # get file name and index of start frame
        measurement_data_path ,measurement_mask_path = self.slices[index]

        # load data and mask
        image = np.load(measurement_data_path)
        mask = np.load(measurement_mask_path)

        # normalization (image only) 
        image = normalize(image)

        transformed = self.tfms(image=image, mask=mask)
        image = transformed['image']
        mask = transformed['mask']

        mask = (mask > 0).astype(np.float32)
        mask = mask.astype(np.int64)

        image = preprocess_image(image)

        # return torch.tensor(image), torch.LongTensor(mask)
        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.int64)


def collate_fn(inputs):
    batch = dict()
    batch[0] = torch.stack([i[0] for i in inputs], dim=0)
    batch[1] = torch.stack([i[1] for i in inputs], dim=0)

    return batch

def get_dataset(
    train_paths, 
    valid_paths,
    test_paths,
    img_size,
    target_image_size, # in synology dataset we have H = 182 W = 218, -> must be 218x218
    number_of_slices_per_measurement
):
    train_tfms = train_transforms(img_size)
    valid_tfms = valid_transforms(img_size)
    test_tfms = valid_transforms(img_size)

    train_dataset = SegmentationDataset(
        train_paths,
        train_tfms,
        target_image_size,
        number_of_slices_per_measurement
    )
    valid_dataset = SegmentationDataset(
        valid_paths,
        valid_tfms,
        target_image_size,
        number_of_slices_per_measurement
    )
    test_dataset = SegmentationDataset(
        test_paths,
        test_tfms,
        target_image_size,
        number_of_slices_per_measurement
    )
    return train_dataset, valid_dataset, test_dataset

def get_data_loaders(train_dataset, valid_dataset, test_dataset, batch_size):
    train_data_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUM_WORKERS,
        shuffle=True,
        pin_memory=True,
        collate_fn=collate_fn
    )
    valid_data_loader = DataLoader(
        valid_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUM_WORKERS,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn
    )
    test_data_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUM_WORKERS,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return train_data_loader, valid_data_loader, test_data_loader