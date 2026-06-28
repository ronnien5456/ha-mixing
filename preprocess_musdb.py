import os
import numpy as np
import soundfile as sf
import stempeg
import librosa
import scipy
import torch
from  hl_sim import HearingLossSimulator
from listener_augmentor import ClarityListenerAugmentor
from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from clarity.predictor.torch_msbg import MSBGHearingModel
from clarity.evaluator.msbg.msbg import Ear

from automix.utils_data_normalization import (
    lufs_normalize, compute_stft, get_eq_matching, get_SPS
)

TARGET_SR = 16000
AUDIOGRAM_FREQ = np.array([250, 500, 1000, 2000, 4000, 8000])


def local_get_eq_matching(audio_t, ref_spec, sr=44100, n_fft=65536, hop_length=1024, lufs=-14):
   stft_matrix = librosa.stft(audio_t, n_fft=n_fft, hop_length=hop_length, center=True)
   audio_spec = np.mean(np.abs(stft_matrix), axis=1)

   diff_eq = ref_spec / np.maximum(1e-7, audio_spec)

   clean_diff_eq = np.squeeze(diff_eq)

   normalized_frq = np.linspace(0.0, 1.0, len(clean_diff_eq), dtype=np.float32)

   ntaps = 1025
   diff_filter = scipy.signal.firwin2(
        ntaps,
        normalized_frq,
        clean_diff_eq,
        window='hamming',
        antisymmetric=False
   )

   processed_mono = scipy.signal.lfilter(diff_filter, 1.0, audio_t)

   processed_mono_peak = np.max(np.abs(processed_mono))
   if processed_mono_peak > 1.0:
       processed_mono = processed_mono / processed_mono_peak


   return lufs_normalize(processed_mono, sr, lufs)

def preprocess_all_stems(musdb_raw_dir, cached_output_dir, target_lufs=-35):

    os.makedirs(cached_output_dir, exist_ok=True)

    STEM_INDICES = {
        "drums": 1,
        "bass": 2,
        "other": 3,
        "vocals": 4
    }

    n_fft_eq = 65536
    hop_eq = 16384
    window_eq = np.sqrt(np.hanning(n_fft_eq + 1)[:-1])

    for file_name in os.listdir(musdb_raw_dir):
      if file_name.endswith('.stem.mp4'):
        song_title = file_name.replace(".stem.mp4", "").strip()
        song_out_dir = os.path.join(cached_output_dir, song_title)

        if os.path.exists(song_out_dir):
           print(f"{song_out_dir} already exists. Skipping this song.")
           continue

        os.makedirs(song_out_dir, exist_ok=True)

        full_file_path = os.path.join(musdb_raw_dir, file_name)
        print(f"Demuxing & Preprocessing: {song_title}")

        info = stempeg.Info(full_file_path)
        total_duration = info.duration(0)

        try:
          if total_duration > 30.0:
            stems, sr = stempeg.read_stems(full_file_path, sample_rate=16000, start=30, duration=6)
          else:
            stems, sr = stempeg.read_stems(full_file_path, sample_rate=16000, start=5, duration=6)
        except Exception as e:
          print(f" Error reading {file_name}: {e}. Skipping track.")
          continue
        

        
        mix_audio = stems[0]

        mix_norm = lufs_normalize(mix_audio, sr, target_lufs, log=False)

        mix_D = compute_stft(np.expand_dims(mix_norm[:, 0], 1), hop_eq, n_fft_eq, window_eq)
        mix_spec_ref = np.mean(np.abs(mix_D), axis=0)

        sf.write(os.path.join(song_out_dir, "mixture.wav"), mix_norm, sr, subtype='PCM_16')
        
        profile = ClarityListenerAugmentor(json_path="listeners.CPC1_train.json").get_random_listener_profile()

        #sample from realistic hearing aid profiles

        # hl_sim = HearingLossSimulator(sr=sr)

        for stem_name, index in STEM_INDICES.items():

            print(f"--- DEBUG SENSING FOR {stem_name} (Index {index}) ---")
            print("Shape of indexed source data:", stems[index].shape)
            print("-----------------------------------------------")

            stem_audio = stems[index]


            print(f"--- PROCESSING STEM: {stem_name} ---")
            print("Shape of extracted stem_audio:", stem_audio.shape)
            print("Max volume level in this stem:", np.max(np.abs(stem_audio)))

            if np.max(np.abs(stem_audio)) == 0:
               print(f"Skipping processing for silent stem: {stem_name}")
               simulated_stereo = np.zeros((96000, 2))
               output_wav_path = os.path.join(song_out_dir, f"{stem_name}_{profile['id']}.wav")
               sf.write(output_wav_path, simulated_stereo, sr, subtype='PCM_16') 
               continue 


            print(f"\n======== DIAGNOSING CRASH ON STEM: {stem_name} ========")
            print(f"Raw Input Max Peak: {np.max(np.abs(stem_audio)):.4f}")  

            if stem_audio.ndim > 1:
               mono_audio = np.mean(stem_audio, axis=1)
            else:
               mono_audio = stem_audio

            eq_mapped = local_get_eq_matching(
                    audio_t=mono_audio,
                    ref_spec=mix_spec_ref,
                    sr=sr,
                    n_fft=n_fft_eq,
                    hop_length=hop_eq,
                    lufs=target_lufs
                )

            eq_mapped_peak = np.max(np.abs(eq_mapped))
            if eq_mapped_peak > 1.0:
              eq_mapped = eq_mapped / eq_mapped_peak

            left_audio = eq_mapped.copy()
            right_audio = eq_mapped.copy()

            print(f"Post-EQ Match Max Peak: {np.max(np.abs(left_audio)):.4f}")

            user_audiogram_l = np.array(profile["loss_left"])
            user_audiogram_r = np.array(profile["loss_right"])

            audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
            audiogram_obj_r = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            diff_ear_l = MSBGHearingModel(audiogram=user_audiogram_l, audiometric=AUDIOGRAM_FREQ, sr=44100).to(device)
            diff_ear_r = MSBGHearingModel(audiogram=user_audiogram_r, audiometric=AUDIOGRAM_FREQ, sr=44100).to(device)
            
            # simulated_left = hl_sim.apply(left_audio, profile["loss_left"])
            # simulated_right = hl_sim.apply(right_audio,profile["loss_right"])

            left_audio = torch.from_numpy(left_audio).float().unsqueeze(0)
            right_audio = torch.from_numpy(right_audio).float().unsqueeze(0)

            simulated_left= diff_ear_l(left_audio)
            simulated_right= diff_ear_r(right_audio)

            simulated_left = simulated_left.squeeze(0).detach().cpu().numpy()
            simulated_right = simulated_right.squeeze(0).detach().cpu().numpy()


            print(f"Post-Simulator Left Max Peak: {np.max(np.abs(simulated_left)):.4f}")
            print(f"Post-Simulator Right Max Peak: {np.max(np.abs(simulated_right)):.4f}")

            simulated_audio = np.stack([simulated_left, simulated_right], axis=1)
            print(f"Stacked Stereo Shape: {simulated_audio.shape} | Max Peak: {np.max(np.abs(simulated_audio)):.4f}")

            max_peak = np.max(np.abs(simulated_audio))
            if max_peak > 1.0:
               print(f"Peak exceeded 1.0. Scaling down by factor of {max_peak:.4f}")
               simulated_audio = simulated_audio / max_peak
            
            print(f"Post-Scaling Max Peak: {np.max(np.abs(simulated_audio)):.4f}")
          
            final_processed_stem = lufs_normalize(simulated_audio, sr, target_lufs, log=False)
            print(f"lufs_normalize succeeded. Final Max Peak: {np.max(np.abs(final_processed_stem)):.4f}")

            final_peak = np.max(np.abs(final_processed_stem))
            if final_peak > 1.0:
                print(f" Final LUFS normalization caused clipping ({final_peak:.4f}). Applying emergency peak scale down.")
                final_processed_stem = final_processed_stem / final_peak

            print("====================================================\n")
              

            if final_processed_stem.ndim == 1:
                final_processed_stem = np.expand_dims(final_processed_stem, axis=1)


            output_wav_path = os.path.join(song_out_dir, f"{stem_name}_{profile['id']}.wav")
            sf.write(output_wav_path, final_processed_stem, sr, subtype='PCM_16')

if __name__ == "__main__":
   musdb_raw_dir = "musdb18/train"
   cached_output_dir = "preprocessed_audio/train"
    
   preprocess_all_stems(musdb_raw_dir, cached_output_dir)