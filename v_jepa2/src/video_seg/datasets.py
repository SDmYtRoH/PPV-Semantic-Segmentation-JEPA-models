import torch
import numpy as np
import os
import albumentations as A

from torch.utils.data import Dataset, DataLoader
from src.video_seg.config import Config

def preprocess_video(video):
    video = video.copy()  # (T, H, W)

    # add the channel and copy 3 times
    video = np.repeat(video[:, :, None], 3, axis=2)  # (T, H, W, 3)
    # To C, H, W.
    # video = video.transpose(2, 3, 0, 1)  # (3, T, H, W)
    # video = video.transpose(3, 0, 1, 2)  # (T, H, W, 3)
    video = video.transpose(3, 2, 0, 1)  # (T,3, H, W)

    return video


def normalize(data):
    data =  data.copy()
    brain_mask = data > 0

    # check whether there is any valid data (i.e., the brain_mask is not empty)
    if brain_mask.any():
        mean = data[brain_mask].mean()
        std = data[brain_mask].std()
        data[brain_mask] = (data[brain_mask] - mean) / std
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
        number_of_slices_per_measurement=Config.NUMBER_OF_SLICES_PER_MEASUREMENT,
        chunk_size=Config.CHUNK_SIZE,
        stride=Config.STRIDE
    ):
            
        self.paths = paths
        self.samples = sorted(os.listdir(paths))
        self.tfms = tfms
        self.number_of_slices_per_measurement = number_of_slices_per_measurement
        self.chunk_size = chunk_size
        self.stride = stride

        self.list_of_unique_id = set( ["-".join(file_name.split("-")[:4]) for file_name in self.samples] ) # create set of unique id for each measurement, because in path we have 4 parameters that define measurement: case, start_slice, end_slice, modality. We need to group files by measurement, because in __getitem__ we will load 64 slices for each measurement.
        
        self.videos = []

        for id in self.list_of_unique_id:
            for frame in range(0, number_of_slices_per_measurement - chunk_size + 1, stride):
                # create path to our measurement 
                measurement_data_path = os.path.join(self.paths, f"{id}-{frame}-{frame + chunk_size - 1}-t2f.npy")
                measurement_mask_path = os.path.join(self.paths, f"{id}-{frame}-{frame + chunk_size - 1}-seg.npy")
                self.videos.append((measurement_data_path, measurement_mask_path))
        
    def __len__(self):
        # count file in path
        return len(self.videos)
    
    def __getitem__(self, index):
        # get file name and index of start frame
        measurement_data_path ,measurement_mask_path = self.videos[index]

        # load data and mask
        video = np.load(measurement_data_path)
        mask = np.load(measurement_mask_path)

        # normalization (image only) 
        video = normalize(video)

        transformed = self.tfms(image=video, mask=mask)
        video = transformed['image']
        mask = transformed['mask']

        mask = (mask > 0).astype(np.float32)

        weight_map = np.ones_like(mask, dtype=np.float32)
        weight_map[mask > 0] = 5.0

        mask = mask.astype(np.int64)

        video = preprocess_video(video)

        # return torch.tensor(video), torch.LongTensor(mask)
        return (
            torch.tensor(video, dtype=torch.float32), 
            torch.tensor(mask, dtype=torch.int64),
            torch.tensor(weight_map, dtype=torch.float32)
            )


def collate_fn(inputs):
    batch = dict()
    batch[0] = torch.stack([i[0] for i in inputs], dim=0)
    batch[1] = torch.stack([i[1] for i in inputs], dim=0)
    batch[2] = torch.stack([i[2] for i in inputs], dim=0)

    return batch

def get_dataset(
    train_paths, 
    valid_paths,
    test_paths,
    img_size,
    number_of_slices_per_measurement,
    chunk_size,
    stride
):
    train_tfms = train_transforms(img_size)
    valid_tfms = valid_transforms(img_size)

    train_dataset = SegmentationDataset(
        train_paths,
        train_tfms,
        number_of_slices_per_measurement,
        chunk_size,
        stride
    )
    valid_dataset = SegmentationDataset(
        valid_paths,
        valid_tfms,
        number_of_slices_per_measurement,
        chunk_size,
        stride
    )
    test_dataset = SegmentationDataset(
        test_paths,
        valid_tfms,
        number_of_slices_per_measurement,
        chunk_size,
        stride
    )
    return train_dataset, valid_dataset, test_dataset

def get_data_loaders(train_dataset, valid_dataset, test_dataset, batch_size):
    train_data_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUMBER_OF_WORKERS,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=False
    )
    valid_data_loader = DataLoader(
        valid_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUMBER_OF_WORKERS,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=False
    )
    test_data_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        drop_last=False, 
        num_workers=Config.NUMBER_OF_WORKERS,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=False
    )

    return train_data_loader, valid_data_loader, test_data_loader