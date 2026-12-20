# VegeGAN

VegeGAN produces ten MODIS NDVI maps at 16-day intervals over Illinois. It combines five recent NDVI observations, a five-year seasonal NDVI prior, land cover, and daily CWRF fields. Because the model uses climate inputs for the target period, the 160-day experiment is a **conditional hindcast**.

The generator uses a trend evolution module (TEM), Crossformer climate encoders, and a recurrent U²-Net with SPADE conditioning. Spatial, temporal, and patch discriminators provide adversarial supervision during training.

## Installation

Run the following commands from the repository root in a Python 3.11 or 3.12 environment. For GPU training, install a CUDA-compatible build of PyTorch 2.5.1 first.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q *.py
python Trainer.py --help
```

## Preparing the data

Use the same seven-digit sample ID in all three directories. For example, ID 1 corresponds to the following files.

| File | Array shape | Contents |
| --- | --- | --- |
| `data/ndvi/0000001.npy` | `[25, 1, 256, 256]` | 10 seasonal prior maps, 5 recent observations, 10 targets |
| `data/climate/0000001.npy` | `[15, 400, 2, 2]` | 15 normalized CWRF variables on a 2 × 2 grid |
| `data/landcover/0000001.npy` | `[256, 256]` | Integer land-cover indices for the 17-entry embedding |

For each target composite, compute the prior at the same location and seasonal period over the preceding five years. The climate array reserves the first 160 daily entries for the prior period. The generator reads entries `160:240` for recent conditions and the TEM reads `240:400` for the target period. The first 160 entries are unused in the current training loop.

Prepare land-cover indices in the range 0–16 and handle fill values before indexing. For raw MCD12Q1 class codes 1–17, subtract one from valid codes once. Keep the same mapping for training and inference. Clamping unconverted codes would merge classes 16 and 17.

Provide a CSV with a `train` column containing the numeric training IDs. For example, `data/split.csv` could start with

```csv
train
1
2
3
4
```

The study uses 2008–2016 for training, 2017–2018 for validation, and 2019–2020 for testing. `Trainer.py` reads only the `train` column. Keep validation and test samples separate.

## Training VegeGAN

The example uses the command-line defaults. Use separate output directories and log directories for different seeds.

```bash
python Trainer.py \
  --data_root data \
  --id_csv data/split.csv \
  --device cuda:0 \
  --batch_size 4 \
  --num_epochs 120 \
  --lr_gen 0.001 \
  --lr_dis 0.001 \
  --w_recon 1.0 \
  --w_hf 0.04 \
  --w_gan 0.5 \
  --seed 2026 \
  --save_root outputs/checkpoints \
  --image_save_dir outputs/images \
  --log_dir runs/vegegan
```

The three loss weights control L1 reconstruction, spatial gradients, and adversarial supervision, respectively. Use a batch size of at least two. The loader drops incomplete batches.

## Monitoring and checkpoints

```bash
tensorboard --logdir runs/vegegan
```

Every tenth epoch, the trainer writes prediction previews to `outputs/images/` and saves separate model weights under `outputs/checkpoints/`. For inference, load the generator, TEM, and land-cover embedding from the same run and epoch. The three discriminators are used only during training.

## Single-sample inference

Set `sample` to a prepared sample ID and `epoch` to a saved checkpoint. The example uses epoch 10 to illustrate the file names. It reads no target NDVI values as model inputs.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import torch
from Trainer import Generator_full, TEM_Cross_Attn, LandcoverEmbedding, set_seed

sample, epoch = "0000001", 10
data, weights = Path("data"), Path("outputs/checkpoints")
device = "cuda:0" if torch.cuda.is_available() else "cpu"

def load(model, folder, prefix):
    path = weights / folder / f"{prefix}-{epoch}.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()

def read(folder):
    return torch.from_numpy(np.load(data / folder / f"{sample}.npy")).to(device)

gen = load(Generator_full(frames=10, device=device), "gen", "gen")
tem = load(TEM_Cross_Attn(), "tem_cross", "tem-cross")
land = load(LandcoverEmbedding(), "land", "land")
ndvi = read("ndvi")[:15, 0].float().unsqueeze(0)
climate = read("climate").float().unsqueeze(0)
lc = read("landcover").long().reshape(1, 1, 256, 256)

set_seed(2026)
with torch.inference_mode():
    delta = tem(ndvi[:, :10], climate[:, :, 240:400])
    trend = (ndvi[:, 14:15] + delta.cumsum(dim=1)).unsqueeze(2)
    condition = land(lc, timesteps=10, ndvi_init=trend)
    pred = gen(ndvi[:, 10:15], climate[:, :, 160:240], condition)
    assert pred.shape == (1, 10, 1, 256, 256)
    np.save(f"pred_{sample}.npy", pred[0].cpu().numpy())
PY
```

The saved array has shape `[10, 1, 256, 256]`. Crossformer samples router tensors during each forward pass, including evaluation. For repeatable comparisons, record the seed, batch size, sample order, and software environment.

## Evaluation scope

The study selects checkpoints by validation RMSE before testing. The training script saves candidate weights and leaves validation and checkpoint selection to the user. The public code expects preprocessed arrays. The dataset, split manifests, pretrained weights, and scripts for reproducing the paper's tables are not bundled with this release.
