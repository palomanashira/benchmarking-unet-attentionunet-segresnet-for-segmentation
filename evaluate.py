"""Run a trained checkpoint over the held-out test set and save predictions.

Example:
    python evaluate.py --model segresnet --checkpoint runs/segresnet/saved_model/saved_model_980.tar \\
        --data-dir /path/to/Task09_Spleen --output-dir runs/segresnet/predictions
"""

import argparse
import os

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceLoss
from torch.utils.data import DataLoader

from dataset import spleenDatasetTest
from network import build_model


def save_numpy_to_nifti(img, affine, out_path):
    img = np.asarray(img, dtype=np.float64)
    img = np.ascontiguousarray(img)

    affine = np.asarray(affine, dtype=np.float64)

    nifti = nib.Nifti1Image(img, affine)
    nifti.set_data_dtype(np.float64)
    nifti.header.set_xyzt_units('mm')

    nib.save(nifti, out_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["unet", "attention_unet", "segresnet"], required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to a saved_model_*.tar file")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True, help="Where to save pred_<id>.nii.gz files")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    model = build_model(args.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    dice_loss = DiceLoss(include_background=True)

    testset = spleenDatasetTest(args.data_dir)
    testloader = DataLoader(testset, batch_size=1, shuffle=True)

    for batch in testloader:

        with torch.no_grad():
            batch = {k: v.to(device, dtype=torch.float32) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            image = batch['image']
            label = batch['label']
            affine = batch['affine']
            id = batch['id'][0]

            pred_label = torch.sigmoid(model(image))
            pred_label = (pred_label > 0.5).float()

            loss = dice_loss(pred_label, label)
            print(loss.item())
            save_numpy_to_nifti(pred_label[0, 0].detach().cpu().numpy(), affine[0].cpu().numpy(), f"{args.output_dir}/pred_{id}.nii.gz")


if __name__ == "__main__":
    main()
