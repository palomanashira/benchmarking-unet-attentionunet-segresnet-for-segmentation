# ISSUES
# image comes with shape 512, 512, 55. the third dimension cannot be devided by 2 properly are they meant to know to resample them or something
# cuda out of memory error, can do htop and delete remenants
# in 26 spleen is cut off

import glob
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class spleenDataset(Dataset):
    def __init__(self, data_dir):
        super(spleenDataset, self).__init__()

        self.data_list = []
        data_path = data_dir
        self.images_list = sorted(glob.glob(f'{data_path}/imagesTr/spleen*'))[:32]
        self.labels_list = sorted(glob.glob(f'{data_path}/labelsTr/spleen*'))[:32]

        for idx in tqdm(range(len(self.labels_list))):

            image = nib.load(self.images_list[idx]).get_fdata()
            image = (image - image.min())/ (image.max() - image.min())

            label = nib.load(self.labels_list[idx])

            affine = label.affine
            label = label.get_fdata()

            image = torch.nn.functional.interpolate(torch.from_numpy(image)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)
            label = torch.nn.functional.interpolate(torch.from_numpy(label)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)

            id = self.images_list[idx].split('/')[-1].split('.')[0]

            sample = {
                'image': image,
                'label': label,
                'affine': affine,
                'id': id,
            }

            self.data_list.append(sample)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        return self.data_list[index]


class spleenDatasetVal(Dataset):
    def __init__(self, data_dir):
        super(spleenDatasetVal, self).__init__()

        self.data_list = []
        data_path = data_dir
        self.images_list = sorted(glob.glob(f'{data_path}/imagesTr/spleen*'))[32:36]
        self.labels_list = sorted(glob.glob(f'{data_path}/labelsTr/spleen*'))[32:36]

        for idx in tqdm(range(len(self.labels_list))):

            image = nib.load(self.images_list[idx]).get_fdata()
            image = (image - image.min())/ (image.max() - image.min())

            label = nib.load(self.labels_list[idx])

            affine = label.affine
            label = label.get_fdata()

            image = torch.nn.functional.interpolate(torch.from_numpy(image)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)
            label = torch.nn.functional.interpolate(torch.from_numpy(label)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)

            id = self.images_list[idx].split('/')[-1].split('.')[0]

            sample = {
                'image': image,
                'label': label,
                'affine': affine,
                'id': id,
            }

            self.data_list.append(sample)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        return self.data_list[index]

class spleenDatasetTest(Dataset):
    def __init__(self, data_dir):
        super(spleenDatasetTest, self).__init__()

        self.data_list = []
        data_path = data_dir
        self.images_list = sorted(glob.glob(f'{data_path}/imagesTr/spleen*'))[36:]
        self.labels_list = sorted(glob.glob(f'{data_path}/labelsTr/spleen*'))[36:]

        for idx in tqdm(range(len(self.labels_list))):

            image = nib.load(self.images_list[idx]).get_fdata()
            image = (image - image.min())/ (image.max() - image.min())

            label = nib.load(self.labels_list[idx])

            affine = label.affine
            label = label.get_fdata()

            image = torch.nn.functional.interpolate(torch.from_numpy(image)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)
            label = torch.nn.functional.interpolate(torch.from_numpy(label)[None][None], size=(128, 128, 64), mode='nearest').squeeze(0)

            id = self.images_list[idx].split('/')[-1].split('.')[0]

            sample = {
                'image': image,
                'label': label,
                'affine': affine,
                'id': id,
            }

            self.data_list.append(sample)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        return self.data_list[index]
