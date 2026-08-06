import json
import numpy as np

class ClarityAudiogramProvider:
    # Hardcoded audiograms (left ear ID, right ear ID) for each severity tier.
    SEVERITY_MAP = {
        'moderate': ('L0200', 'L0203'),
        'severe': ('L0201', 'L0203'),
    }

    def __init__(self, json_path, severity='moderate'):
        with open(json_path, 'r') as f:
            self.listener_db = json.load(f)
        self.listener_ids = list(self.listener_db.keys())
        self.target_indices = [0, 1, 2, 3, 5, 7]

        if severity not in self.SEVERITY_MAP:
            raise ValueError(f"severity must be one of {list(self.SEVERITY_MAP.keys())}")

        self.severity = severity
        self.left_id, self.right_id = self.SEVERITY_MAP[severity]
        print(f"Using {severity} audiogram: left={self.left_id}, right={self.right_id}")


    def get_random_listener_profile(self):
        listener_l = self.listener_db[self.left_id]
        listener_r = self.listener_db[self.right_id]

        if "audiogram_levels_l" not in listener_l or "audiogram_levels_r" not in listener_l:
            raise ValueError(f"Listener {self.left_id} missing audiogram data")
        if "audiogram_levels_l" not in listener_r or "audiogram_levels_r" not in listener_r:
            raise ValueError(f"Listener {self.right_id} missing audiogram data")

        full_loss_l = np.array(listener_l["audiogram_levels_l"], dtype=np.float32)
        full_loss_r = np.array(listener_r["audiogram_levels_r"], dtype=np.float32)

        sloping_loss_l = full_loss_l[self.target_indices]
        sloping_loss_r = full_loss_r[self.target_indices]

        return {
            "id": (self.left_id, self.right_id),
            "loss_left": sloping_loss_l,
            "loss_right": sloping_loss_r
        }
        
        