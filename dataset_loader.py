import os
import random
import torch
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
import scipy.signal
import numpy as np


class PreprocessedMUSDBDataset(Dataset):

    
    def __init__(self, root_dir, folder_names, target_sr=44100, duration_sec=1):
        self.root_dir = root_dir
        self.folder_names = folder_names
        self.target_sr = target_sr
        self.max_samples = target_sr * duration_sec


    def __len__(self):
        return len(self.folder_names)
    
    def _load_and_format(self, path):
        waveform, sr = sf.read(path)
        print(f"After load: {waveform.shape}")

        waveform = torch.from_numpy(waveform)
        
        # waveform = waveform.transpose(0, 1)
        print(f"After tensor: {waveform.shape}")

        # if waveform.shape[0] == 1:
        #     waveform = waveform.unsqueeze(0)
        #     print(f"After unsqueeze: {waveform.shape}")

        if waveform.dim() == 1:
          waveform = waveform.unsqueeze(1)
            
        # elif waveform.shape[0]==2:

        #     if waveform.shape[0] > 1 and waveform.shape[1] > 1:
        #       waveform = waveform.transpose(0, 1)

        #     if waveform.shape[0]>2 :
        #       waveform = waveform[:2, :]

        print(f"After tensor: {waveform.shape}")

        if sr != self.target_sr:
            num_samples = int(len(waveform) * self.target_sr / sr)
            # waveform_np = waveform.numpy()
            # resampled = scipy.signal.resample(waveform_np, num_samples,axis=1)
            resampled = scipy.signal.resample(waveform, num_samples, axis=0)
            waveform = torch.from_numpy(resampled)

        print(f"After All: {waveform.shape}")
        print(f"Number of sampls is: {self.max_samples}")
        print(f"Shape 1 of waveform is: {waveform.shape[1]}")

        if waveform.shape[0] < self.max_samples:
            pad_len = self.max_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0,0,0, pad_len))
        else:
            waveform = waveform[:self.max_samples,:]

        print(f"Final shape of waveform is: {waveform.shape}")

        if waveform.shape[0] == 1:
            waveform = waveform.repeat(1, 2)

        return waveform
    
    def __getitem__(self, idx):
        song_folder = os.path.join(self.root_dir, self.folder_names[idx])

        stems = []
        mixture_tensor = None
        id_name = ""

        for file in sorted(os.listdir(song_folder)):
            file_path = os.path.join(song_folder, file)

            if "mixture" in file.lower():
                mixture_tensor = self._load_and_format(file_path)
            elif file.endswith(('.wav')):
                filename = file[:-4]
                id_name = filename[-5:]
                stem_tensor = self._load_and_format(file_path)
                stems.append(stem_tensor)

        stems_tensor = torch.stack(stems, dim=0) 

        if mixture_tensor.dim() == 2:
           mixture_tensor = mixture_tensor.unsqueeze(0) 

        if stem_tensor.dim() == 2:
          stem_tensor = stem_tensor.unsqueeze(0)
       
        print("check size")
        print(stems_tensor.shape)

        # mixture_tensor = mixture_tensor.unsqueeze(0)

        print("check size 2")
        print(mixture_tensor.shape)

        concat_tensor = torch.cat([mixture_tensor,stems_tensor], dim=0)

        print("check size 3")
        print(concat_tensor.shape)


        return concat_tensor,id_name