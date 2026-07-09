import numpy as np
import json
import torch
import torch.nn as nn
from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from clarity.predictor.torch_msbg import MSBGHearingModel
from listener_augmentor import ClarityListenerAugmentor

AUDIOGRAM_FREQ = [250, 500, 1000, 2000, 4000, 8000]

class HearingAidSimulator():
   
   def __init__(self,nfir=220,sample_rate=16000):
      
      self.nfir = nfir
      self.sample_rate = sample_rate

   def apply(self,predictions,targets,ha_ids):

      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      
      ha_audio = []
      corrected_audio = []
      target_ha_audio = []

      for i in range(predictions.shape[0]):    
         #   listener_id = file_names[i][-5:]
           profile = ha_ids[i]

         #   with open("listeners.CPC1_all.json", 'r', encoding='utf-8') as file:
         #      database = json.load(file)

         #   profile = database[listener_id]

         #   del profile["audiogram_levels_l"][4]
         #   del profile["audiogram_levels_l"][6]

         #   del profile["audiogram_levels_r"][4]
         #   del profile["audiogram_levels_r"][6]

           ha_prescription = NALR(nfir=self.nfir, sample_rate=self.sample_rate)

           user_audiogram_l = np.array(profile["loss_left"])
           user_audiogram_r = np.array(profile["loss_right"])

           audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
           audiogram_obj_r = Audiogram(levels=user_audiogram_r, frequencies=AUDIOGRAM_FREQ)

           filter_coefficients_l, _ = ha_prescription.build(audiogram_obj_l)
           filter_coefficients_r, _= ha_prescription.build(audiogram_obj_r)

           predictions3d = predictions[i].unsqueeze(0)
           targets3d = targets[i].unsqueeze(0)

           weight_l = torch.tensor(filter_coefficients_l, dtype=torch.float32).view(1, 1, -1).to(device)
           weight_r = torch.tensor(filter_coefficients_r, dtype=torch.float32).view(1, 1, -1).to(device)

           predictions_left = predictions3d[:, 0:1, :]
           predictions_right = predictions3d[:, 1:2, :]

           target_audio_left = targets3d[:, 0:1, :]
           target_audio_right = targets3d[:, 1:2, :]
   
           ha_out_l = torch.nn.functional.conv1d(predictions_left, weight_l, padding="same")
           ha_out_r = torch.nn.functional.conv1d(predictions_right, weight_r, padding="same")

           ha_out_target_l = torch.nn.functional.conv1d(target_audio_left, weight_l, padding="same")
           ha_out_target_r = torch.nn.functional.conv1d(target_audio_right, weight_r, padding="same")

           target_ha_output = torch.cat([ha_out_target_l, ha_out_target_r], dim=1)

           differentiable_ha_output = torch.cat([ha_out_l, ha_out_r], dim=1)

           differentiable_ha_output = torch.clamp(differentiable_ha_output, min=-1, max=1)

           diff_ear_l = MSBGHearingModel(audiogram=user_audiogram_l, audiometric=AUDIOGRAM_FREQ, sr=self.sample_rate).to(device)
           diff_ear_r = MSBGHearingModel(audiogram=user_audiogram_r, audiometric=AUDIOGRAM_FREQ, sr=self.sample_rate).to(device)
           
           input_to_ear_l = differentiable_ha_output[:, 0, :]
           input_to_ear_r = differentiable_ha_output[:, 1, :]

           simulated_audio_l = diff_ear_l(input_to_ear_l)
           simulated_audio_r = diff_ear_r(input_to_ear_r)

           target_left = target_ha_output[:, 0, :]
           target_right = target_ha_output[:, 1, :] 

           stereo_ha = torch.stack([input_to_ear_l, input_to_ear_r], dim=1)
           stereo_aid = torch.stack([simulated_audio_l, simulated_audio_r], dim=1)
           stereo_ha_target = torch.stack([target_left, target_right], dim=1)

           stereo_ha = stereo_ha.squeeze(0)
           stereo_aid = stereo_aid.squeeze(0)
           stereo_ha_target = stereo_ha_target.squeeze(0)
         #   differentiable_ha_output = differentiable_ha_output.squeeze(0)
           
           ha_audio.append(stereo_ha)
           corrected_audio.append(stereo_aid)
           target_ha_audio.append(stereo_ha_target)


      return ha_audio,corrected_audio,target_ha_audio