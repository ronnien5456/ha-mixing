import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import openl3


class PreprocessedMUSDBDataset(Dataset):
    
    
    def __init__(self, root_dir, folder_names, target_sr=44100, duration_sec=10,precompute_embeddings=True):
        self.root_dir = root_dir
        self.folder_names = folder_names
        self.target_sr = target_sr
        self.max_samples = target_sr * duration_sec

        if precompute_embeddings:
            self.embeddings = []
            for idx in range(len(folder_names)):
                song_folder = os.path.join(self.root_dir, self.folder_names[idx])
                song_file = os.path.join(song_folder,"mixture.wav")
                emb = openl3generate(song_file)
                self.embeddings.append(emb)
                def openl3generate(audio_path, sr=44100):
                    audio, _ = torchaudio.load(audio_path)
                    audio = audio.numpy().squeeze()

                    emb, _ = openl3.get_audio_embedding(
                        audio, sr,
                        content_type="music",
                        embedding_size=512,
                        hop_size=0.1
                    )

                    return emb.mean(axis=0)
        else:
            self.embeddings = None

    def __len__(self):
        return len(self.folder_names)
    
    def _load_and_format(self, path):
        waveform, sr = torchaudio.load(path)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(sr, self.target_sr)
            waveform = resampler(waveform)

        if waveform.shape[-1] < self.max_samples:
            pad_len = self.max_samples - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
        else:
            waveform = waveform[:, :self.max_samples]

        return waveform.squeeze(0)
    
    def __getitem__(self, idx):
        song_folder = os.path.join(self.root_dir, self.folder_names[idx])

        stems = []
        mixture_tensor = None

        for file in sorted(os.listdir(song_folder)):
            file_path = os.path.join(song_folder, file)

            if "mixture" in file.lower():
                mixture_tensor = self._load_and_format(file_path)
            elif file.endswith(('.wav')):
                stem_tensor = self._load_and_format(file_path)
                stems.append(stem_tensor)

        stems_tensor = torch.stack(stems, dim=0) 

        mixture_tensor = mixture_tensor.unsqueeze(0)

        return stems_tensor, mixture_tensor