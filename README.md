# Benchmarking U-Net, Attention U-Net and SegResNet for spleen segmentation

A benchmark of three 3D segmentation architectures -- a hand-written U-Net, MONAI's
`AttentionUnet`, and MONAI's `SegResNet` -- on the Medical Segmentation Decathlon's
[Task09_Spleen](http://medicaldecathlon.com/) dataset (41 labelled abdominal CT
volumes, binary spleen mask). All three models are trained with the same data
pipeline, loss, and training budget so their results are directly comparable.

## Data

Download Task09_Spleen from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
and point `--data-dir` at the folder containing `imagesTr/` and `labelsTr/` (41 cases).
As in the original script, cases are split by fixed position after sorting by
filename: the first 32 are `spleenDataset` (train), the next 4 are `spleenDatasetVal`
(checkpoint selection), and the rest are `spleenDatasetTest` (held out until
`evaluate.py` is run) -- see [`dataset.py`](dataset.py).

## Repo structure

```
network.py    - UNet (hand-written) + factory for MONAI AttentionUnet/SegResNet
dataset.py    - spleenDataset / spleenDatasetVal / spleenDatasetTest: same
                per-volume min/max normalisation + 128x128x64 resize as the
                original, split by fixed position (train/val/test)
train.py      - CLI training entry point (one model per run, selected by --model)
evaluate.py   - reloads a checkpoint, runs it over spleenDatasetTest, prints
                per-case Dice loss, and saves each prediction as a NIfTI volume
results/      - training-loss plots from the three completed runs
```

## Running it

```bash
# train one model (repeat with --model unet / attention_unet / segresnet)
python train.py --model segresnet --data-dir /path/to/Task09_Spleen --output-dir runs/segresnet

# reload a checkpoint and generate predictions + per-case Dice loss on the held-out
# test set (never seen during training or checkpoint selection)
python evaluate.py --model segresnet --checkpoint runs/segresnet/saved_model/saved_model_980.tar \
    --data-dir /path/to/Task09_Spleen --output-dir runs/segresnet/predictions
```

## Known issues

- **Case `spleen_26`** was noted during development as having the spleen cut off by
  the scan's field of view -- a genuine data-quality issue worth excluding or
  flagging in any future retrain, not a code bug.
- **Preprocessing** resizes every volume to a fixed 128x128x64 voxel grid with
  nearest-neighbour interpolation and normalises intensity per-volume by min/max,
  following the tutorial this project is based on; this means volumes with
  different native spacing are resampled by different amounts, and a single
  intensity outlier can skew a volume's normalisation.

## Requirements

See [`requirements.txt`](requirements.txt). Tested with MONAI 1.3+ and PyTorch 2.1+
on CUDA.

## License

[MIT](LICENSE)
