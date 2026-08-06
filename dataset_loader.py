import os
import random
import torch
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
import scipy.signal
import numpy as np


class PreprocessedMUSDBDataset(Dataset):

    
    def __init__(self, root_dir, folder_names, target_sr=44100, length= 44100):
        self.root_dir = root_dir
        self.folder_names = folder_names
        self.target_sr = target_sr
        self.max_samples = length
        self.stem_names = ['vocals', 'bass', 'drums', 'other']


    def __len__(self):
        return len(self.folder_names)
    
    def load_and_format(self, path):
        
        waveform, sr = sf.read(path)

        waveform = waveform[np.any(waveform != 0, axis=1)]
        
        waveform = torch.from_numpy(waveform).float()

        if sr != self.target_sr:
            num_samples = int(len(waveform) * self.target_sr / sr)
            resampled = scipy.signal.resample(waveform.numpy(), num_samples, axis=0)
            waveform = torch.from_numpy(resampled).float()
        
        if waveform.shape[0] < self.max_samples:
            pad_len = self.max_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, 0, 0, pad_len))
        else:
            waveform = waveform[:self.max_samples, :]
        
        
        return waveform.permute(1, 0) 
    
    def __getitem__(self, idx):
        song_folder = os.path.join(self.root_dir, self.folder_names[idx])
        
        stem_files = {name: None for name in self.stem_names}
        mixture_tensor = None
        
        for file in sorted(os.listdir(song_folder)):
            file_path = os.path.join(song_folder, file)
            
            if not file.endswith(('.wav')):
                continue
            
            if "mixture" in file.lower():
                mixture_tensor = self.load_and_format(file_path)
            else:
                for stem_name in self.stem_names:
                    if stem_name in file.lower():
                        stem_files[stem_name] = self.load_and_format(file_path)
                        break
        
        stems_tensor = torch.stack([stem_files[name] for name in self.stem_names], dim=0)
        
        model_input = torch.cat([mixture_tensor.unsqueeze(0), stems_tensor], dim=0)
        
        # Output shape:[5,2,samples]
        return model_input,self.folder_names[idx]