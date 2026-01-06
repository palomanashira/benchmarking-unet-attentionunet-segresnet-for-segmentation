# seg res net and attention unet
#trimeshlab and pymesh

# ISSUES
# image comes with shape 512, 512, 55. the third dimension cannot be devided by 2 properly are they meant to know to resample them or something
# cuda out of memory error, have to do htop and delete remenants
# in 26 spleen is cut off

import glob
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset
import monai
import torch
from torch.utils.data import DataLoader
from monai.losses import DiceLoss
from tqdm import tqdm
import os
from datetime import datetime
import matplotlib.pyplot as plt
from network import UNet
import shutil

def save_numpy_to_nifti(img, affine, out_path):
    img = np.asarray(img, dtype=np.float64)
    img = np.ascontiguousarray(img)  

    affine = np.asarray(affine, dtype=np.float64)

    nifti = nib.Nifti1Image(img, affine)
    nifti.set_data_dtype(np.float64)     
    nifti.header.set_xyzt_units('mm')        

    nib.save(nifti, out_path)

device = 'cuda'
n_epoch = 1000
lr = 1e-4 # 1e-4 for unet, 1e-3 for attention unet, and seg net

class spleenDataset(Dataset):
    def __init__(self, data_split='train'):
        super(spleenDataset, self).__init__()

        self.data_list = []
        data_path = '/scratch/users/k20111668/Task09_Spleen'
        self.images_list = sorted(glob.glob(f'{data_path}/imagesTr/spleen*'))[:32]
        self.labels_list = sorted(glob.glob(f'{data_path}/labelsTr/spleen*'))[:32]

        for idx in tqdm(range(len(self.labels_list))):#len(self.labels_list)
            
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
    def __init__(self, data_split='train'):
        super(spleenDatasetVal, self).__init__()

        self.data_list = []
        data_path = '/scratch/users/k20111668/Task09_Spleen'
        self.images_list = sorted(glob.glob(f'{data_path}/imagesTr/spleen*'))[32:]
        self.labels_list = sorted(glob.glob(f'{data_path}/labelsTr/spleen*'))[32:]

        for idx in tqdm(range(len(self.labels_list))):#len(self.labels_list)
            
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

trainset = spleenDataset(data_split='train')
trainloader = DataLoader(trainset, batch_size=8, shuffle=True)
validationset = spleenDatasetVal(data_split='train')
validationloader = DataLoader(validationset, batch_size=8, shuffle=True)

# model = monai.networks.nets.AttentionUnet(
#             spatial_dims=3,
#             in_channels=1,
#             out_channels=1,
#             channels=(8,16,32,64,128),
#             strides=(2, 2, 2, 2,1),
#         ).to(device)

# model = monai.networks.nets.SegResNet(
#               spatial_dims=3, 
#               init_filters=8, 
#               in_channels=1, 
#               out_channels=1, 
#               act='leakyRELU', 
#               norm='INSTANCE', 
#               use_conv_final=True, 
#               blocks_down=(1, 2, 2, 4), 
#               blocks_up=(1, 1, 1), 
#               ).to(device)


model = UNet().to(device)

optimiser = torch.optim.Adam(model.parameters(), lr=lr)

dice_loss = DiceLoss(
    include_background=True,
)

loss_history = np.full((n_epoch + 1), np.nan)
val_history = np.full((n_epoch + 1), np.nan)

save_dir = f"/scratch/users/k20111668/spleen_Unet_results_{datetime.now().strftime('%Y-%m-%d-%H_%M_%S')}"
os.makedirs(save_dir, exist_ok=False)

best_model = float('inf')

for epoch in tqdm(range(n_epoch + 1)):
    model.train()
    iteration_loss = []

    for batch in trainloader:
        batch = {k: v.to(device, dtype=torch.float32) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        optimiser.zero_grad()

        image = batch['image']
        label = batch['label']
        id = batch['id']
        affine = batch['affine'][0].cpu().numpy()

        pred_label = torch.sigmoid(model(image))

        loss = dice_loss(pred_label, label)
        iteration_loss.append(loss.item())

        loss.backward()
        optimiser.step()
        
    loss_history[epoch] = np.mean(iteration_loss)

    print(f"{epoch}/{n_epoch} | Dice Loss: {loss_history[epoch]}")

    if epoch % 10 == 0:
        model.eval()
        val_iteration_losses = []
        with torch.no_grad():
            for val_batch in validationloader:
                val_batch = {k: v.to(device, dtype=torch.float32) if isinstance(v, torch.Tensor) else v for k, v in val_batch.items()}

                image = val_batch['image']
                label = val_batch['label']
                id = val_batch['id']
                affine = val_batch['affine'][0].cpu().numpy()

                pred_label = torch.sigmoid(model(image))

                loss = dice_loss(pred_label, label)
                val_iteration_losses.append(loss.item())

            val_mean = np.mean(val_iteration_losses)
            val_history[epoch] = val_mean

            if val_mean < best_model:
                best_model = val_mean
                save_path = f"{save_dir}/saved_model"
                if os.path.exists(save_path):
                    shutil.rmtree(save_path)
                os.makedirs(save_path)
                torch.save({
                        'model': model.state_dict(),
                        'optimiser_state_dict': optimiser.state_dict(),
                    }, f'{save_path}/saved_model_{epoch}.tar')

    fig, axes = plt.subplots(figsize = [22, 14])
    # axes = axes.flatten()
    axes.plot(range(n_epoch + 1), loss_history, 'o', label='Dice')
    axes.plot(range(n_epoch + 1), val_history, 'o', label='val')
    axes.legend(loc='upper right')
    fig.suptitle('Training Loss Curves', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(f'{save_dir}/training_loss.png')
    plt.close()


# save_dir = '/scratch/users/k20111668/spleen_Unet_results_2025-11-27-08_21_13'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
model = UNet().to(device)

# model = monai.networks.nets.AttentionUnet(
#             spatial_dims=3,
#             in_channels=1,
#             out_channels=1,
#             channels=(8,16,32,64,128),
#             strides=(2, 2, 2, 2,1),
#         ).to(device)
ckpt_path = glob.glob(f"{save_dir}/saved_model/*.tar")[0]

# model = monai.networks.nets.SegResNet(
#               spatial_dims=3, 
#               init_filters=8, 
#               in_channels=1, 
#               out_channels=1, 
#               act='leakyRELU', 
#               norm='INSTANCE', 
#               use_conv_final=True, 
#               blocks_down=(1, 2, 2, 4), 
#               blocks_up=(1, 1, 1), 
#               ).to(device)

checkpoint = torch.load(ckpt_path, map_location='cpu')
model.load_state_dict(checkpoint['model'])
dice_loss = DiceLoss(include_background=True)

validationset = spleenDatasetVal(data_split='train')
validationloader = DataLoader(validationset, batch_size=1, shuffle=True)

for batch in validationloader:

    with torch.no_grad():
        batch = {k: v.to(device, dtype=torch.float32) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        image = batch['image']
        label = batch['label']
        affine = batch['affine']
        id = batch['id'][0]

        pred_label = torch.sigmoid(model(image))
        pred_label  = (pred_label > 0.5).float()

        loss = dice_loss(pred_label, label)
        print(loss.item())
        save_numpy_to_nifti(pred_label[0,0].detach().cpu().numpy(), affine[0].cpu().numpy(), f"{save_dir}/pred_{id}.nii.gz")





        



