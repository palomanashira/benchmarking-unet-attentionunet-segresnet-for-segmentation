"""Train one of {unet, attention_unet, segresnet} on MSD Task09_Spleen.

Example:
    python train.py --model segresnet --data-dir /path/to/Task09_Spleen --output-dir ./runs/segresnet
"""

import argparse
import os
import shutil

import numpy as np
import torch
from matplotlib import pyplot as plt
from monai.losses import DiceLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import spleenDataset, spleenDatasetVal
from network import build_model

# 1e-4 for unet, 1e-3 for attention unet and segresnet
DEFAULT_LR = {"unet": 1e-4, "attention_unet": 1e-3, "segresnet": 1e-3}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["unet", "attention_unet", "segresnet"], required=True)
    parser.add_argument("--data-dir", required=True, help="Path to the Task09_Spleen directory")
    parser.add_argument("--output-dir", required=True, help="Where to write checkpoints/loss plot")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None, help="Defaults to the per-model value used originally")
    parser.add_argument("--val-interval", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.model]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_epoch = args.epochs
    os.makedirs(args.output_dir, exist_ok=False)

    trainset = spleenDataset(args.data_dir)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
    validationset = spleenDatasetVal(args.data_dir)
    validationloader = DataLoader(validationset, batch_size=args.batch_size, shuffle=True)

    model = build_model(args.model).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    dice_loss = DiceLoss(
        include_background=True,
    )

    loss_history = np.full((n_epoch + 1), np.nan)
    val_history = np.full((n_epoch + 1), np.nan)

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

        if epoch % args.val_interval == 0:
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
                    save_path = f"{args.output_dir}/saved_model"
                    if os.path.exists(save_path):
                        shutil.rmtree(save_path)
                    os.makedirs(save_path)
                    torch.save({
                            'model': model.state_dict(),
                            'optimiser_state_dict': optimiser.state_dict(),
                        }, f'{save_path}/saved_model_{epoch}.tar')

        fig, axes = plt.subplots(figsize = [22, 14])
        axes.plot(range(n_epoch + 1), loss_history, 'o', label='Dice')
        axes.plot(range(n_epoch + 1), val_history, 'o', label='val')
        axes.legend(loc='upper right')
        fig.suptitle('Training Loss Curves', fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(f'{args.output_dir}/training_loss.png')
        plt.close()


if __name__ == "__main__":
    main()
