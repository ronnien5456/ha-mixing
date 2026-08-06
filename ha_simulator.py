import numpy as np
import json
import torch
import torch.nn as nn

from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from hearing_loss import HearingLoss
from MSBG.audiogram import Audiogram as MSBGAudiogram
from listener_augmentor import ClarityListenerAugmentor
from clarity.predictor.torch_msbg import MSBGHearingModel

AUDIOGRAM_FREQ = [250, 500, 1000, 2000, 4000, 8000]

class HearingAidSimulator():
   
   def __init__(self, nfir=200, sample_rate=44100, device=None):
      self.nfir = nfir
      self.sample_rate = sample_rate
      
      if device is None:
         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      else:
         self.device = device

      # Cache expensive hearing-aid/ear-simulation objects per listener profile
      self._filter_cache = {}
      self._ear_model_cache = {}
      self._orig_ear_model_cache = {}

   def apply(self, predictions, targets,profile, use_original_msbg=False):

      ha_audio = []
      corrected_audio = []
      target_ha_audio = []

      #The Net returns [1, batch, 2, samples] so squeeze leading dimension
      if predictions.dim() > 3:
         predictions = predictions.squeeze(0)
      if targets.dim() > 3:
         targets = targets.squeeze(0)

      #Cast to float32 since it could have been converted to fp16 for stereoloss for autocast
      predictions = predictions.float()
      targets = targets.float()

      for i in range(predictions.shape[0]): 

         user_audiogram_l = np.array(profile["loss_left"])
         user_audiogram_r = np.array(profile["loss_right"])
         
         ha_prescription = NALR(nfir=self.nfir, sample_rate=self.sample_rate)
         
         audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
         audiogram_obj_r = Audiogram(levels=user_audiogram_r, frequencies=AUDIOGRAM_FREQ)
         
         filter_coefficients_l, _ = ha_prescription.build(audiogram_obj_l)
         filter_coefficients_r, _ = ha_prescription.build(audiogram_obj_r)
         
         weight_l = torch.tensor(filter_coefficients_l, dtype=torch.float32).view(1, 1, -1).to(self.device)
         weight_r = torch.tensor(filter_coefficients_r, dtype=torch.float32).view(1, 1, -1).to(self.device)
            
         predictions_sample = predictions[i]
         targets_sample = targets[i]
         
         #Add batch dimension for conv1d
         predictions_left = predictions_sample[0:1].unsqueeze(0)
         predictions_right = predictions_sample[1:2].unsqueeze(0)
         target_left = targets_sample[0:1].unsqueeze(0)
         target_right = targets_sample[1:2].unsqueeze(0)
         
         ha_out_l = torch.nn.functional.conv1d(predictions_left, weight_l, padding="same")
         ha_out_r = torch.nn.functional.conv1d(predictions_right, weight_r, padding="same")
         
         ha_out_target_l = torch.nn.functional.conv1d(target_left, weight_l, padding="same")
         ha_out_target_r = torch.nn.functional.conv1d(target_right, weight_r, padding="same")
         
         differentiable_ha_output = torch.cat([ha_out_l, ha_out_r], dim=1)
         target_ha_output = torch.cat([ha_out_target_l, ha_out_target_r], dim=1)
         
         differentiable_ha_output = torch.clamp(differentiable_ha_output, min=-1, max=1)
         target_ha_output = torch.clamp(target_ha_output, min=-1, max=1)
         
         target_left_final = target_ha_output[:, 0, :]
         target_right_final = target_ha_output[:, 1, :]
         
         stereo_ha = differentiable_ha_output.squeeze(0) 
         stereo_ha_target = torch.stack([target_left_final, target_right_final], dim=1).squeeze(0) 
         
         # HA output to feed into the ear model per channel
         input_to_ear_l = differentiable_ha_output[:, 0, :]
         input_to_ear_r = differentiable_ha_output[:, 1, :]

         if use_original_msbg:   
            orig_ear_l = MSBGHearingModel(
               audiogram=user_audiogram_l,
               audiometric=np.array(AUDIOGRAM_FREQ),
               sr=self.sample_rate,
               device=str(self.device)
            ).to(self.device)
            orig_ear_r = MSBGHearingModel(
               audiogram=user_audiogram_r,
               audiometric=np.array(AUDIOGRAM_FREQ),
               sr=self.sample_rate,
               device=str(self.device)
            ).to(self.device)

            simulated_audio_l = orig_ear_l(input_to_ear_l.float())[0]
            simulated_audio_r = orig_ear_r(input_to_ear_r.float())[0]

            stereo_aid = torch.stack([simulated_audio_l, simulated_audio_r], dim=0)  
         else:  
            audiogram_l = MSBGAudiogram(levels=user_audiogram_l, cfs=np.array(AUDIOGRAM_FREQ))
            audiogram_r = MSBGAudiogram(levels=user_audiogram_r, cfs=np.array(AUDIOGRAM_FREQ))
            diff_ear_l = HearingLoss(audiogram_l).to(self.device)
            diff_ear_r = HearingLoss(audiogram_r).to(self.device)

            simulated_audio_l = diff_ear_l(input_to_ear_l.to(torch.float64))[0].to(torch.float32)
            simulated_audio_r = diff_ear_r(input_to_ear_r.to(torch.float64))[0].to(torch.float32)

            #Corrected_audio: prediction after hearing aid + ear simulator (clamp to target range)
            stereo_aid = torch.clamp(
               torch.stack([simulated_audio_l, simulated_audio_r], dim=0), min=-1.0, max=1.0
            )
         
         ha_audio.append(stereo_ha.float())
         corrected_audio.append(stereo_aid.float())
         target_ha_audio.append(stereo_ha_target.float())

      return ha_audio, target_ha_audio, corrected_audio