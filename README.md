# Hearing-Aid-Aware Music Mixing

Fine-tuning the [FxNorm-Automix](https://github.com/sony/FxNorm-automix)
model to produce music mixes optimized for hearing aid users.

FxNorm-Automix (Martínez-Ramírez et al., ISMIR 2022, Sony) is an automatic
music mixing system trained on "wet" multitrack data via an effect
normalization pipeline. This project builds on its pretrained
CAFX-TDCN-LSTM mixing network.

## Problem

Standard automatic music mixing optimizes for listeners with normal hearing.
For hearing aid users with sensorineural hearing loss, hearing aid systems can
treat continuous musical notes (e.g. flute) as unwanted noise or echo. This can
make vocals clearer but reduces the overall musical quality for the listener.

## Approach

A pretrained FxNorm-Automix model is fine-tuned inside a differentiable hearing-aid simulation loop:

The loss is computed after both the hearing aid and the listener's hearing
loss are applied, so gradients flow back through the whole chain and the
network learns to compensate for the listener's audiogram.

Two models were trained — one for a moderate and one for a severe
audiogram (NAL-R prescription, 200-tap FIR, 44.1 kHz).

## Repository contents

| File | Description |
|---|---|
| `mixmodel.ipynb` | Training and evaluation notebook (Google Colab) |
| `dataset_loader.py` | `PreprocessedMUSDBDataset` — loads mixture + stems from preprocessed MUSDB folders |
| `ha_simulator.py` | `HearingAidSimulator` — differentiable NALR hearing aid + MSBG ear model |
| `listener_provider.py` | `ClarityAudiogramProvider` — loads audiograms from Clarity Challenge listener data |
| `requirements.txt` | Python dependencies |

## Evaluation

- HAAQI (Hearing-Aid Audio Quality Index) per listener, per ear
- Loudness / spectral / panning / dynamic MAPE (FxNorm-AutoMix metrics)
- Losses compared: `L_a`, `L_b`, multi-resolution STFT (auraloss)

Results are written to `ha_eval_results/` as per-song, per-batch, and
summary CSVs plus a HAAQI boxplot.

## Reproduce

The pipeline is designed for Google Colab:

1. Mount Google Drive and place the following archives in `MyDrive/`:
   - `preprocessed_audio_train.zip` / `preprocessed_audio_test.zip` —
     preprocessed MUSDB18 multitracks (mixture + stems)
   - `FxNorm.zip` — zipped
     [FxNorm-Automix](https://github.com/sony/FxNorm-automix) repository
   - `torch_msbg_mbstoi-main.zip` — zipped
     [torch_msbg_mbstoi](https://github.com/BUTSpeechFIT/torch_msbg_mbstoi)
     repository: a PyTorch re-implementation of the original Clarity MSBG
     model
     ([Žmolíková & Černocký, 2021](https://claritychallenge.org/clarity2021workshop/papers/Clarity_2021_paper_zmolikova.pdf))
   - `clarity_CC-master.zip` — the
     [Clarity library](https://github.com/claritychallenge/clarity),
     used for the hearing-aid (NALR) and ear (MSBG) simulation and HAAQI
     evaluation
   - `listeners.CPC1_all.json` — audiograms from the Clarity Challenge
     listener dataset
   - `current_model_for_mixture.params` — pretrained FxNorm-AutoMix weights
   - `ours_S_La.py` / `ours_S_Lb.py` — training configs from the
     FxNorm-Automix repository (`configs/ISMIR/`)
2. Run `mixmodel.ipynb` top-to-bottom (GPU runtime recommended).
3. To train/evaluate the moderate model, set
   `HEARING_LOSS_SEVERITY = 'moderate'` in the training and evaluation
   cells and re-run.
