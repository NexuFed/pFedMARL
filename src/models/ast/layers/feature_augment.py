import logging

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchvision

logger = logging.getLogger(__name__)


class AugmentMelWave(nn.Module):
    def __init__(
        self,
        sr: int = 16000,
        speed_perturb: list[float] = [
            1.2,
            1.1,
            0.9,
            0.8,
            0.7,
            0.6,
        ],  # [0.9, 1.1, 1.0, 1.0, 1.0]
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.vol_transform = torchaudio.transforms.Vol(gain=0.5, gain_type="amplitude")
        self.speed_perturb = torchaudio.transforms.SpeedPerturbation(sr, speed_perturb)
        # self.noise_add = torchaudio.transforms.AddNoise(0.1)

        prob = 0.3

        self.transforms = nn.Sequential(
            # torchvision.transforms.RandomApply([
            #     torchaudio.transforms.SpeedPerturbation(sr, speed_perturb)
            # ], p=prob),
            # torchvision.transforms.RandomApply([
            #     torchaudio.transforms.AddNoise()
            # ], p=prob),
            torchvision.transforms.RandomApply(
                [torchaudio.transforms.TimeMasking(50, iid_masks=False)], p=prob
            ),
            torchvision.transforms.RandomApply(
                [torchaudio.transforms.PitchShift(sr, n_steps=1).to("cuda")], p=prob
            ),
            torchvision.transforms.RandomApply(
                [torchaudio.transforms.Vol(gain=2.0, gain_type="amplitude")], p=prob
            ),
            torchvision.transforms.RandomApply(
                [torchvision.transforms.RandomHorizontalFlip(p=1)], p=prob
            ),
            torchvision.transforms.RandomApply(
                [torchvision.transforms.RandomVerticalFlip(p=1)], p=prob
            ),
        )

    def forward(self, x):
        x = self.transforms(x)
        return x


class AugmentMelSTFT(nn.Module):
    def __init__(
        self,
        n_mels=128,
        sr=32000,
        win_length=800,
        hopsize=320,
        n_fft=1024,
        freqm=48,
        timem=192,
        htk=False,
        fmin=0.0,
        fmax=None,
        norm=1,
        fmin_aug_range=1,
        fmax_aug_range=1000,
    ):
        torch.nn.Module.__init__(self)
        # adapted from: https://github.com/CPJKU/kagglebirds2020/commit/70f8308b39011b09d41eb0f4ace5aa7d2b0e806e
        # Similar config to the spectrograms used in AST: https://github.com/YuanGongND/ast

        if freqm == 0:
            self.freqm = torch.nn.Identity()
        else:
            self.freqm = torchaudio.transforms.FrequencyMasking(freqm, iid_masks=True)
        if timem == 0:
            self.timem = torch.nn.Identity()
        else:
            self.timem = torchaudio.transforms.TimeMasking(timem, iid_masks=True)

        self.affine_transfomer = torchvision.transforms.RandomAffine(
            degrees=(0, 0), translate=(0, 0), scale=(1.0, 1.5)
        )

        self.augmentations = [
            self.affine_transfomer,
            self.time_masking,
            self.time_shift,
        ]  # , self.frequency_masking

    def time_shift(self, lmbe, shift_max=10):
        """Shift the LMEB along the time axis"""
        shift_max = lmbe.size(-1) // 2
        shift = np.random.randint(-shift_max, shift_max)
        return torch.roll(lmbe, shifts=shift, dims=-1)

    def frequency_masking(self, x, max_mask_size=10):
        """Randomly mask out a portion of the frequency bands"""
        x = self.freqm(x, mask_value=x.min())
        return x

    def time_masking(self, x, max_mask_size=10):
        """Randomly mask out a portion of the time frames"""
        x = self.timem(x, mask_value=x.min())
        return x

    def add_noise(self, x, noise_level=0.2):
        # noise_level = np.random.uniform(0, x.max() * noise_level)
        noise = torch.randn(1).to(x) * x.max() * noise_level

        noise = torch.randn_like(x) * noise_level
        return x + noise

    def forward(self, x):
        # melspec = (melspec + 4.5) / 5.  # fast normalization

        aug = np.random.choice(self.augmentations)
        x = aug(x)
        x = self.add_noise(x)

        return x


class AugmentAnomaly(nn.Module):
    def __init__(self, freqm=20, timem=50):
        super().__init__()

        self.freqm = torchaudio.transforms.FrequencyMasking(freqm, iid_masks=True)
        self.timem = torchaudio.transforms.TimeMasking(timem, iid_masks=True)

        self.augmentations = [
            self.frequency_masking,
            self.time_masking,
            self.frequency_shift,
        ]  # , self.scaling, self.time_shift

    def frequency_shift(self, lmbe, shift_max=10):
        """Shift the LMEB along the time axis"""
        shift_max = lmbe.size(-2) // 2
        shift = np.random.randint(-shift_max, shift_max)
        return torch.roll(lmbe, shifts=shift, dims=-2)

    def frequency_masking(self, x, max_mask_size=10):
        """Randomly mask out a portion of the frequency bands"""
        # num_mel_bins = lmbe.size(1)
        # mask_size = np.random.randint(0, max_mask_size)
        # mask_start = np.random.randint(0, num_mel_bins - mask_size)
        # lmbe[:, mask_start:mask_start + mask_size] = 0

        x = self.freqm(x, mask_value=x.max() / 2)
        return x

    def time_masking(self, x, max_mask_size=10):
        """Randomly mask out a portion of the time frames"""
        # num_time_steps = lmbe.size(2)
        # mask_size = np.random.randint(0, max_mask_size)
        # mask_start = np.random.randint(0, num_time_steps - mask_size)
        # lmbe[:, :, mask_start:mask_start + mask_size] = 1.0

        x = self.timem(x, mask_value=x.max() / 2)
        return x

    def mixup(self, lmbe1, lmbe2, alpha=0.5):
        """Mix the LMEB with another different LMEB"""
        return alpha * lmbe1 + (1 - alpha) * lmbe2

    def scaling(self, lmbe, scale_factor=1.5):
        """Scale the log mel spectrogram to simulate volume changes"""
        return lmbe * scale_factor

    def forward(self, x):
        aug = np.random.choice(self.augmentations)

        return aug(x)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("WebAgg")

    import matplotlib.pyplot as plt
    from torchaudio.utils import download_asset

    SAMPLE_WAV = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    wav, sr = torchaudio.load(SAMPLE_WAV)

    fig, axs = plt.subplots(10, 4, figsize=(10 * 4, 4 * 4))
    for i in range(0, 10):
        # Test LMBE
        lmbes = LMBE(
            n_frames=10,
            n_mels=128,
            frame_hop_length=10,
            n_fft=1024,
            hop_length=320,
            power=2,
            fmax=8000,
            fmin=0,
            win_length=800,
            sr=16000,
        )
        feature = lmbes(wav)

        # Test AugmentMelWave
        augment_mel_wave = AugmentMelWave()
        augment_wav = augment_mel_wave(wav)
        augment_wav = lmbes(augment_wav)

        # Test AugmentMelSTFT
        augment_mel_stft = AugmentMelSTFT(freqm=40, timem=50)
        augment_feature = augment_mel_stft(feature)

        augment_negative = AugmentAnomaly()
        augment_negative = augment_negative(feature)

        axs[i][0].imshow(feature[0].detach().numpy())
        axs[i][0].set_title("LMBE")
        axs[i][1].imshow(augment_feature[0].detach().numpy())
        axs[i][1].set_title("AugmentMelSTFT")
        axs[i][2].imshow(augment_wav[0].detach().numpy())
        axs[i][2].set_title("AugmentMelWave")
        axs[i][3].imshow(augment_negative[0].detach().numpy())
        axs[i][3].set_title("AugmentAnomaly")

    plt.tight_layout()
    plt.show()
