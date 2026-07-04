import numpy as np
import json
import torch
import torch.nn as nn
from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from clarity.predictor.torch_msbg import MSBGHearingModel
import torchaudio.functional as F
import pyloudnorm as pyln
from listener_augmentor import ClarityListenerAugmentor

AUDIOGRAM_FREQ = [250, 500, 1000, 2000, 4000, 8000]

class HearingAidSimulator():
   
   def __init__(self,nfir=220,sample_rate=16000):
      
      self.nfir = nfir
      self.sample_rate = sample_rate

   def apply(self,predictions,targets,file_names):

      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

      corrected_audio = []
      target_audio = []

      for i in range(predictions.shape[0]):
           
           listener_id = file_names[i][-5:]

           with open("listeners.CPC1_all.json", 'r', encoding='utf-8') as file:
              database = json.load(file)

           profile = database[listener_id]

           del profile["audiogram_levels_l"][4]
           del profile["audiogram_levels_l"][6]

           del profile["audiogram_levels_r"][4]
           del profile["audiogram_levels_r"][6]

           ha_prescription = NALR(nfir=self.nfir, sample_rate=self.sample_rate)

           user_audiogram_l = np.array(profile["audiogram_levels_l"])
           user_audiogram_r = np.array(profile["audiogram_levels_r"])

           audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
           audiogram_obj_r = Audiogram(levels=user_audiogram_r, frequencies=AUDIOGRAM_FREQ)

           filter_coefficients_l, _ = ha_prescription.build(audiogram_obj_l)
           filter_coefficients_r, _= ha_prescription.build(audiogram_obj_r)

           predictions3d = predictions[i].unsqueeze(0)

           weight_l = torch.tensor(filter_coefficients_l, dtype=torch.float32).view(1, 1, -1).to(device)
           weight_r = torch.tensor(filter_coefficients_r, dtype=torch.float32).view(1, 1, -1).to(device)

           predictions_left = predictions3d[:, 0:1, :]
           predictions_right = predictions3d[:, 1:2, :]
   
           ha_out_l = torch.nn.functional.conv1d(predictions_left, weight_l, padding="same")
           ha_out_r = torch.nn.functional.conv1d(predictions_right, weight_r, padding="same")

           differentiable_ha_output = torch.cat([ha_out_l, ha_out_r], dim=1)

           differentiable_ha_output = torch.clamp(differentiable_ha_output, min=-1, max=1)

           diff_ear_l = MSBGHearingModel(audiogram=user_audiogram_l, audiometric=AUDIOGRAM_FREQ, sr=self.sample_rate).to(device)
           diff_ear_r = MSBGHearingModel(audiogram=user_audiogram_r, audiometric=AUDIOGRAM_FREQ, sr=self.sample_rate).to(device)
           
           print("check1")
           input_to_ear_l = differentiable_ha_output[:, 0, :]
           input_to_ear_r = differentiable_ha_output[:, 1, :]

           simulated_audio_l = diff_ear_l(input_to_ear_l)
           simulated_audio_r = diff_ear_r(input_to_ear_r) 

           targets3d = targets[i].unsqueeze(0)
           print("check2")

           target_audio_left = targets3d[:, 0:1, :].squeeze(1)
           target_audio_right = targets3d[:, 1:2, :].squeeze(1)

           simulated_target_l = diff_ear_l(target_audio_left)
           simulated_target_r = diff_ear_r(target_audio_right)

           stereo_aid = torch.stack([simulated_audio_l, simulated_audio_r], dim=1)
           stereo_target = torch.stack([simulated_target_l, simulated_target_r], dim=1)

           stereo_aid = stereo_aid.squeeze(0)
           stereo_target = stereo_target.squeeze(0)
         #   differentiable_ha_output = differentiable_ha_output.squeeze(0)

           corrected_audio.append(stereo_aid)
           target_audio.append(stereo_target)


      return corrected_audio,target_audio