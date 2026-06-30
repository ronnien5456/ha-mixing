import numpy as np
import json
import torch
import torch.nn as nn
from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from listener_augmentor import ClarityListenerAugmentor

AUDIOGRAM_FREQ = [250, 500, 1000, 2000, 4000, 8000]

class HearingAidSimulator():
   
   def __init__(self,nfir=220,sample_rate=16000):
      
      self.nfir = nfir
      self.sample_rate = sample_rate

   def apply(self,predictions,file_names):

      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

      corrected_audio = []

      for i in range(predictions.shape[0]):
           
           listener_id = file_names[i][-5:]

           with open("listeners.CPC1_all.json", 'r', encoding='utf-8') as file:
              database = json.load(file)

           profile = database[listener_id]

           del profile["audiogram_levels_l"][4]
           del profile["audiogram_levels_l"][6]

           del profile["audiogram_levels_r"][4]
           del profile["audiogram_levels_r"][6]

           ha_prescription = NALR(nfir=220, sample_rate=16000)

           user_audiogram_l = np.array(profile["audiogram_levels_l"])
           user_audiogram_r = np.array(profile["audiogram_levels_r"])

           audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
           audiogram_obj_r = Audiogram(levels=user_audiogram_r, frequencies=AUDIOGRAM_FREQ)

           filter_coefficients_l, _ = ha_prescription.build(audiogram_obj_l)
           filter_coefficients_r, _= ha_prescription.build(audiogram_obj_r)


           weight_l = torch.tensor(filter_coefficients_l, dtype=torch.float32).view(1, 1, -1).to(device)
           weight_r = torch.tensor(filter_coefficients_r, dtype=torch.float32).view(1, 1, -1).to(device)


           predictions3d = predictions[i].unsqueeze(0)

           ha_out_l = torch.nn.functional.conv1d(predictions3d[:, 0:1, :], weight_l, padding="same")
           ha_out_r = torch.nn.functional.conv1d(predictions3d[:, 1:2, :], weight_r, padding="same")
           stereo_aid = torch.cat([ha_out_l, ha_out_r], dim=1)

           stereo_aid = stereo_aid.squeeze(0)

           corrected_audio.append(stereo_aid)

      return corrected_audio