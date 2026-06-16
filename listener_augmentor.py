import json
import random
import numpy as np

class ClarityListenerAugmentor:
    def __init__(self, json_path):
      with open(json_path, 'r') as f:
            self.listener_db = json.load(f)
      self.listener_ids = list(self.listener_db.keys())

      self.target_indices = [0, 1, 2, 3, 5, 7]
    
    def get_random_listener_profile(self):
      
      listener_id = random.choice(self.listener_ids)
      listener = self.listener_db[listener_id]

      full_loss_l = np.array(listener["audiogram_levels_l"], dtype=np.float32)
      full_loss_r = np.array(listener["audiogram_levels_r"], dtype=np.float32)

      sloping_loss_l = full_loss_l[self.target_indices]
      sloping_loss_r = full_loss_r[self.target_indices]

      return {
            "id": listener_id,
            "loss_left": sloping_loss_l,   
            "loss_right": sloping_loss_r   
      }