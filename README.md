# Hearing-Aid-Aware Music Mixing

Fine-tunes the [FxNorm-Automix](https://github.com/sony/FxNorm-automix) deep learning mixing network to produce mixes tailored to a hearing-impaired listener. Each model is trained and evaluated for one fixed audiogram, at either a **moderate** or a **severe** hearing-loss setting.

During training, the predicted mix goes through a hearing aid (NAL-R prescription) and a simulation of hearing loss (MSBG) before the loss is computed against the original reference mix. The network therefore learns a mix that, as the hearing-aid user perceives it, sounds as close as possible to the original song.

## Pipeline

```
stems (vocals, bass, drums, other)
        │
        ▼
FxNorm-Automix Net (pretrained, fine-tuned)
        │  predicted stereo mix
        ▼
NAL-R hearing aid FIR (per ear, from audiogram)
        │
        ▼
MSBG hearing-loss simulator (per ear)
        │  "what the listener hears"
        ▼
loss vs. original reference mixture
```

## Repository contents

| File | Description |
|---|---|
| `mixmodel.ipynb` | End-to-end notebook: environment setup, data loading, fine-tuning, loss curves, and test-set evaluation. Written for Google Colab with a GPU. |
| `dataset_loader.py` | `PreprocessedMUSDBDataset`: loads the mixture and 4 stems per song, removes all-zero frames using the mixture's mask, resamples to 44.1 kHz, and pads or crops to a fixed length. Returns a `[5, 2, samples]` tensor (mixture first, then stems). |
| `listener_provider.py` | `ClarityAudiogramProvider`: returns a fixed audiogram for the chosen severity from the Clarity CPC1 listener file, at 250, 500, 1k, 2k, 4k and 8k Hz. |
| `ha_simulator.py` | `HearingAidSimulator`: applies a per-ear NAL-R FIR filter, then either the differentiable `HearingLoss` model (training) or Clarity's `MSBGHearingModel` (evaluation). |
| `requirements.txt` | Python dependencies. |

### Audiogram settings

| Severity | Left ear | Right ear |
|---|---|---|
| `moderate` | CPC1 listener `L0200` | CPC1 listener `L0203` |
| `severe` | CPC1 listener `L0201` | CPC1 listener `L0203` |

The same audiogram is used throughout training, validation and testing.

## Requirements

- Python 3.10+ and a CUDA GPU. Training uses mixed precision (`torch.amp`).
- `pip install -r requirements.txt`. The notebook also installs `librosa==0.9.2`, `soxbindings` (and the system `sox`/`libsox-dev`), `auraloss[all]` and `pyclarity`.

### External files (not included in this repo)

The notebook expects the following files under `/content/`, as on Colab:

| File / folder | Purpose |
|---|---|
| `FxNorm/` (from `FxNorm.zip`) | [FxNorm-Automix](https://github.com/sony/FxNorm-automix) source, which provides the `automix` package. |
| `current_model_for_mixture.params` | Pretrained FxNorm-Automix weights. |
| `ours_S_La.py`, `ours_S_Lb.py` | FxNorm-Automix training configs. These define the model hyperparameters, learning-rate schedule and the `L_a` / `L_b` stereo losses. |
| `preprocessed_audio/train/<song>/` | Training songs (MUSDB18-style), each folder containing `mixture`, `vocals`, `bass`, `drums` and `other` WAVs, already FxNorm-preprocessed. |
| `preprocessed_audio_test/test/<song>/` | Test songs in the same format. |
| `torch_msbg_mbstoi-main/` | Differentiable MSBG hearing-loss model (`hearing_loss.HearingLoss`). |
| `clarity_CC-master/` | Clarity CEC1 code (MSBG audiogram utilities). |
| `listeners.CPC1_all.json` | Clarity CPC1 listener audiograms. |

## Usage

Open `mixmodel.ipynb` in Colab with a GPU runtime and run the cells in order.

### Training

1. Choose the base config (cell 13): `ours_S_La.py` or `ours_S_Lb.py`.
2. Choose the loss. By default the config's stereo loss (`L_a` / `L_b`) is used. To train with multi-resolution STFT loss instead, run the MR-STFT cell.
3. In the training cell, set:
   ```python
   HEARING_LOSS_SEVERITY = 'severe'   # or 'moderate'
   loss_fn_name = 'L_b'               # label used in checkpoint / log filenames
   total_epochs = 20
   ```
4. Run training. The train/validation split is 80/20 by song folder, seeded with `SEED = 10`. The following outputs are written to `/content/drive/MyDrive/ha_train_models/`:
   - `{severity}_{loss}_training_losses.csv`: per-epoch training and validation loss
   - `best_model_{loss}_{severity}.pt`: lowest validation loss
   - `model_epoch_{loss}_{severity}_0010.pt`: epoch 10 checkpoint
   - `final_model_{loss}_{severity}.pt`: last epoch

### Evaluation

In the final cell, set `model_name`, `HEARING_LOSS_SEVERITY` and the checkpoint path, then run it. For each test batch it:

- generates the mix and saves it to `./output/`
- applies the hearing aid and ear simulation for the same audiogram, saving the result to `./hearing_output/`
- computes:
  - **Losses:** `L_a`, `L_b` and multi-resolution STFT (simulated prediction vs. reference mix)
  - **Mix-feature errors:** loudness difference (LUFS) and spectral, panning and dynamics MAPE, using FxNorm-Automix's feature functions
  - **HAAQI**, using Clarity's `compute_haaqi`, per ear and averaged, comparing the aided prediction with the aided reference (24 kHz, `equalisation=2`, `level1=85`)

Results are saved to `/content/drive/MyDrive/ha_eval_results/`:

- `per_song_haaqi_{model_name}.csv`
- `per_batch_metrics_{model_name}.csv`
- `summary_{model_name}.csv`
- `haaqi_boxplot_{model_name}.png`

## Acknowledgements

- [FxNorm-Automix](https://github.com/sony/FxNorm-automix): Martínez-Ramírez et al., *Automatic music mixing with deep learning and out-of-domain data*, ISMIR 2022.
- [Clarity / pyclarity](https://github.com/claritychallenge/clarity): NAL-R, MSBG, HAAQI and the CPC1 listener data.
- torch_msbg_mbstoi: differentiable MSBG hearing-loss model.
- [MUSDB18](https://sigsep.github.io/datasets/musdb.html): multitrack music dataset.
- [auraloss](https://github.com/csteinmetz1/auraloss): multi-resolution STFT loss.
