import numpy as np
import json
import torch
import torch.nn as nn

from clarity.enhancer.nalr import NALR
from clarity.utils.audiogram import Audiogram
from hearing_loss import HearingLoss
from MSBG.audiogram import Audiogram as MSBGAudiogram
from listener_augmentor import ClarityListenerAugmentor
from clarity.predictor.torch_msbg import MSBGHearingModel as OrigMSBGHearingModel

AUDIOGRAM_FREQ = [250, 500, 1000, 2000, 4000, 8000]

class HearingAidSimulator():
   
   def __init__(self, nfir=200, sample_rate=44100, device=None):
      """
      Hearing Aid Simulator for training pipeline.
      
      Args:
         nfir: Number of FIR filter taps
         sample_rate: Audio sample rate (should match training data)
         device: torch device to use (auto-detect if None)
      """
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

   def apply(self, predictions, targets, ha_ids, ear_sim=True, use_original_msbg=False):
      """
      Apply hearing aid and optional ear simulation pipeline to batch of audio.
      
      Args:
         predictions: Model output predictions [batch, 2, samples]
         targets: Target reference audio [batch, 2, samples]  
         ha_ids: List of listener profile dictionaries for each batch item
         ear_sim: If True (default), also run the MSBG ear simulator. If False,
                  return None for corrected_audio, which is much faster and avoids
                  the non-differentiable parts of the ear model.
         use_original_msbg: If True, use the original (non-differentiable) clarity
                  torch_msbg MSBGHearingModel for evaluation. Default False keeps the
                  differentiable torch_msbg_mbstoi HearingLoss for training.
         
      Returns:
         Tuple of (ha_audio, corrected_audio, target_ha_audio)
         - ha_audio: After hearing aid processing (before ear sim)
         - corrected_audio: After full HA + ear simulation (or None if ear_sim=False)
         - target_ha_audio: Target audio after HA processing (for reference)
      """
      ha_audio = []
      corrected_audio = []
      target_ha_audio = []

      # Squeeze out any leading singleton dimensions from model output.
      # The Net returns [1, batch, 2, samples] due to keepdim=True on sum().
      while predictions.dim() > 3:
         predictions = predictions.squeeze(0)
      while targets.dim() > 3:
         targets = targets.squeeze(0)

      # Cast to float32 for stable hearing aid processing 
      predictions = predictions.float()
      targets = targets.float()

      for i in range(predictions.shape[0]):    
         profile = ha_ids[i]
         profile_id = profile["id"]
         
         user_audiogram_l = np.clip(np.array(profile["loss_left"]), 0.1, 104.9)
         user_audiogram_r = np.clip(np.array(profile["loss_right"]), 0.1, 104.9)
         
         # Use cached NALR filters if available for this listener profile
         if profile_id in self._filter_cache:
            weight_l, weight_r = self._filter_cache[profile_id]
         else:
            ha_prescription = NALR(nfir=self.nfir, sample_rate=self.sample_rate)
            
            audiogram_obj_l = Audiogram(levels=user_audiogram_l, frequencies=AUDIOGRAM_FREQ)
            audiogram_obj_r = Audiogram(levels=user_audiogram_r, frequencies=AUDIOGRAM_FREQ)
            
            filter_coefficients_l, _ = ha_prescription.build(audiogram_obj_l)
            filter_coefficients_r, _ = ha_prescription.build(audiogram_obj_r)
            
            # Convert to differentiable torch tensors
            weight_l = torch.tensor(filter_coefficients_l, dtype=torch.float32).view(1, 1, -1).to(self.device)
            weight_r = torch.tensor(filter_coefficients_r, dtype=torch.float32).view(1, 1, -1).to(self.device)
            
            self._filter_cache[profile_id] = (weight_l, weight_r)
         
         # Extract stereo channels for this sample
         predictions_sample = predictions[i]  # [2, samples]
         targets_sample = targets[i]  # [2, samples]
         
         # Add batch dimension for conv1d: [1, 1, samples]
         predictions_left = predictions_sample[0:1].unsqueeze(0)
         predictions_right = predictions_sample[1:2].unsqueeze(0)
         target_left = targets_sample[0:1].unsqueeze(0)
         target_right = targets_sample[1:2].unsqueeze(0)
         
         # Apply NALR hearing aid filters (differentiable)
         ha_out_l = torch.nn.functional.conv1d(predictions_left, weight_l, padding="same")
         ha_out_r = torch.nn.functional.conv1d(predictions_right, weight_r, padding="same")
         
         # Apply same filters to target for reference
         ha_out_target_l = torch.nn.functional.conv1d(target_left, weight_l, padding="same")
         ha_out_target_r = torch.nn.functional.conv1d(target_right, weight_r, padding="same")
         
         # Combine stereo channels
         differentiable_ha_output = torch.cat([ha_out_l, ha_out_r], dim=1)  # [1, 2, samples]
         target_ha_output = torch.cat([ha_out_target_l, ha_out_target_r], dim=1)
         
         # Clamp both prediction and target HA outputs to the same range so the
         # loss does not compare an unbounded target against a clamped prediction.
         differentiable_ha_output = torch.clamp(differentiable_ha_output, min=-1, max=1)
         target_ha_output = torch.clamp(target_ha_output, min=-1, max=1)
         
         # Prepare outputs
         target_left_final = target_ha_output[:, 0, :]
         target_right_final = target_ha_output[:, 1, :]
         
         # Stack into stereo format
         # ha_audio: prediction after hearing aid only (before ear simulator) - for HAAQI evaluation
         stereo_ha = differentiable_ha_output.squeeze(0)  # [2, samples]
         # target_ha_audio: target after hearing aid only - for HAAQI evaluation
         stereo_ha_target = torch.stack([target_left_final, target_right_final], dim=1).squeeze(0)  # [2, samples]

         # Optional MSBG ear simulation
         stereo_aid = None
         if ear_sim:
            # HA output to feed into the ear model [1, samples] per channel
            input_to_ear_l = differentiable_ha_output[:, 0, :]
            input_to_ear_r = differentiable_ha_output[:, 1, :]

            if use_original_msbg:
               # Original (non-differentiable) MSBGHearingModel for final evaluation
               if profile_id in self._orig_ear_model_cache:
                  orig_ear_l, orig_ear_r = self._orig_ear_model_cache[profile_id]
               else:
                  orig_ear_l = OrigMSBGHearingModel(
                     audiogram=user_audiogram_l,
                     audiometric=np.array(AUDIOGRAM_FREQ),
                     sr=self.sample_rate,
                     device=str(self.device)
                  ).to(self.device)
                  orig_ear_r = OrigMSBGHearingModel(
                     audiogram=user_audiogram_r,
                     audiometric=np.array(AUDIOGRAM_FREQ),
                     sr=self.sample_rate,
                     device=str(self.device)
                  ).to(self.device)
                  self._orig_ear_model_cache[profile_id] = (orig_ear_l, orig_ear_r)

               with torch.no_grad():
                  orig_ear_l.eval()
                  orig_ear_r.eval()
                  simulated_audio_l = orig_ear_l(input_to_ear_l.float())[0]
                  simulated_audio_r = orig_ear_r(input_to_ear_r.float())[0]

               stereo_aid = torch.stack([simulated_audio_l, simulated_audio_r], dim=0)  # [2, samples]
            else:
               # Differentiable torch_msbg_mbstoi HearingLoss for training
               if profile_id in self._ear_model_cache:
                  diff_ear_l, diff_ear_r = self._ear_model_cache[profile_id]
               else:
                  audiogram_l = MSBGAudiogram(levels=user_audiogram_l, cfs=np.array(AUDIOGRAM_FREQ))
                  audiogram_r = MSBGAudiogram(levels=user_audiogram_r, cfs=np.array(AUDIOGRAM_FREQ))
                  diff_ear_l = HearingLoss(audiogram_l).to(self.device)
                  diff_ear_r = HearingLoss(audiogram_r).to(self.device)
                  self._ear_model_cache[profile_id] = (diff_ear_l, diff_ear_r)

               simulated_audio_l = diff_ear_l(input_to_ear_l.to(torch.float64))[0].to(torch.float32)
               simulated_audio_r = diff_ear_r(input_to_ear_r.to(torch.float64))[0].to(torch.float32)

               # corrected_audio: prediction after hearing aid + ear simulator (clamp to target range)
               stereo_aid = torch.clamp(
                  torch.stack([simulated_audio_l, simulated_audio_r], dim=0), min=-1.0, max=1.0
               )  # [2, samples]
         
         ha_audio.append(stereo_ha.float())
         corrected_audio.append(stereo_aid.float() if stereo_aid is not None else None)
         target_ha_audio.append(stereo_ha_target.float())

      return ha_audio, corrected_audio, target_ha_audio