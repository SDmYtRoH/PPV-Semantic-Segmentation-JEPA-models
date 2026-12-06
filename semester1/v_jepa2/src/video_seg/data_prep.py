import os
import numpy as np
import nibabel as nib
from tqdm import tqdm
import os
import shutil
import csv


def split_dataset_by_csv(csv_path,
                         source_dir,
                         target_base,
                         copy=True):
    """Split dataset into train/valid/test according to a CSV file.

    Expects the CSV to contain columns named (case-insensitive) "BraTS Subject ID"
    and "Split" (values like Train / Val / Test). Folder names in
    `source_dir` must match the values in the "BraTS Subject ID" column.

    Parameters:
    - csv_path: path to the CSV file
    - source_dir: directory containing subject folders
    - target_base: base output directory (will contain train/ valid/ test)
    - copy: if True, copy directories; if False, move them

    Returns a dict with counts for each split.
    """
    

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # prepare target dirs
    train_dir = os.path.join(target_base, "train")
    valid_dir = os.path.join(target_base, "valid")
    test_dir = os.path.join(target_base, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # read csv mapping
    mapping = {}
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=';,\t,')
        except csv.Error:
            dialect = csv.excel
            dialect.delimiter = ';'

        reader = csv.DictReader(f, dialect=dialect)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")

        # find header keys case-insensitively
        headers = {h.strip().lower(): h for h in reader.fieldnames if h}
        id_key = headers.get('brats subject id')
        split_key = headers.get('split')
        if id_key is None or split_key is None:
            raise ValueError('CSV must contain "BraTS Subject ID" and "Split" columns')

        for row in reader:
            subj = row.get(id_key, '').strip()
            split_val = row.get(split_key, '').strip().lower()
            if not subj:
                continue
            if split_val in ('val', 'validation', 'valid'):
                s = 'valid'
            elif split_val in ('train', 'training'):
                s = 'train'
            elif split_val in ('test',):
                s = 'test'
            else:
                # unknown split label -> skip
                print(f"Warning: unknown split '{split_val}' for {subj}, skipping")
                continue
            mapping[subj] = s

    counts = {'train': 0, 'valid': 0, 'test': 0}

    for subj, s in mapping.items():
        src = os.path.join(source_dir, subj)
        if not os.path.isdir(src):
            print(f"Warning: source folder not found: {src}")
            continue
        dst = os.path.join(target_base, s, subj)
        if os.path.exists(dst):
            print(f"Skipping existing destination: {dst}")
            continue
        if copy:
            shutil.copytree(src, dst)
        else:
            shutil.move(src, dst)
        counts[s] += 1

    print(f"Split complete. Counts: {counts}")
    return counts


# Function to convert data from NIfTI format to NumPy arrays and save them in .npy format for v-jepa
def convert_split_vjepa(input_dir, split_dir, stride=16, chunk_size=64):

    """Convert data from NIfTI format to NumPy arrays and save them in .npy format for v-jepa. Each t2f.nii.gz and seg.nii.gz file will be converted into separate .npy files. 
    Each file will be named in the format <case>-<start_slice>-<end_slice>-<modality>.npy. Each file will contain 64 frames. 
    The formula is simple, starting from slice 0, with a stride of 16, i.e., 0-63, 16-79, 32-95, and so on. The last slices that do not form a full batch of 64 will not be saved. 
    The function takes as input the path where the files are located and the path where the converted files should be saved."""

    os.makedirs(split_dir, exist_ok=True)
    
    cases = sorted(os.listdir(input_dir))

    for case in tqdm(cases):
        case_dir = os.path.join(input_dir, case)
        base_path = os.path.join(case_dir, case)

        img_path = base_path + "-t2f.nii.gz"
        mask_path = base_path + "-seg.nii.gz"

        # load once
        image = nib.load(img_path)
        mask = nib.load(mask_path)

        image = image.get_fdata()
        mask = mask.get_fdata()

        num_slices = image.shape[-1]
        
        for start_slice in range(0, num_slices, stride):
            end_slice = start_slice + chunk_size - 1
            if end_slice < num_slices:
                img_chunk = image[..., start_slice:end_slice+1]
                mask_chunk = mask[..., start_slice:end_slice+1]
                np.save(os.path.join(split_dir, f"{case}-{start_slice}-{end_slice}-t2f.npy"), img_chunk)
                np.save(os.path.join(split_dir, f"{case}-{start_slice}-{end_slice}-seg.npy"), mask_chunk)

