import numpy as np
import scipy.signal as signal

class HearingAidSimulator:
    def __init__(self, sr=44100):
        self.sr = sr
        #ISO 389-1  reference frequencies
        self.frequencies = np.array([250, 500, 1000, 2000, 4000, 8000])

    def apply(self,audio, hearing_loss_db):
        output_audio = np.copy(audio)

        hearing_loss_db = np.array(hearing_loss_db)
        
        #ISO 389-1  reference k factors 
        k_factors = np.array([25.5, 11.5, 7.0, 9.0, 9.5, 13.0])
        three_freq_average = (hearing_loss_db[1] + hearing_loss_db[2] + hearing_loss_db[3]) / 3
        x_factor = 0.31 * three_freq_average

        nyquist = self.sr / 2

        extended_freqs = np.concatenate(([0], self.frequencies, [nyquist]))

        print(hearing_loss_db)

        target_gains_db = x_factor + (0.05 * hearing_loss_db) + k_factors
        target_gains_db = np.clip(target_gains_db, a_min=0, a_max=None)
        
        aid_gains = db_to_amp(target_gains_db)

        aid_gains_amp = 1/aid_gains

        max_gain = 20
        aid_gains_amp = np.clip(aid_gains_amp, a_min=1.0, a_max=db_to_amp(max_gain))

        extended_gains = np.concatenate(([aid_gains_amp[0]], aid_gains_amp, [aid_gains_amp[-1]]))

        aid_filter = signal.firwin2(101, freq= extended_freqs, gain=extended_gains, fs=self.sr)
        output_audio = signal.filtfilt(aid_filter, 1, output_audio)

        max_val = np.max(np.abs(output_audio))
        if max_val > 1.0:
          output_audio = output_audio / max_val * 0.95
        
        return output_audio

def db_to_amp(x):
    return 10**(x / 20)