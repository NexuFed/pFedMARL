import logging
import sys

import librosa  # type: ignore
import numpy as np
import torch
import torch.nn as nn
import torchaudio  # type: ignore

logger = logging.getLogger(__name__)


class Linear_LMBE(nn.Module):
    def __init__(
        self,
        n_frames: int,
        n_mels: int,
        frame_hop_length: int,
        n_fft: int,
        hop_length: int,
        power: int,
        fmax: int,
        fmin: int,
        win_length: int,
        sr: int = 16000,
        mel_scale: str = "slaney",
        shuffle_vectors: bool = False,
        use_librosa: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.training = False

        self.n_frames = n_frames
        self.n_mels = n_mels
        self.frame_hop_length = int(1)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.power = power
        self.fmax = fmax
        self.fmin = fmin
        self.win_length = win_length
        self.sr = sr
        self.mel_scale = mel_scale

        self.create_vectors = True
        self.shuffle_vectors = shuffle_vectors
        self.use_librosa = use_librosa

        self.dims = self.n_mels * self.n_frames

        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=self.fmin,
            f_max=self.fmax,
            power=self.power,
            normalized=False,
            mel_scale=mel_scale,  # 'htk' or 'slaney'
            norm=mel_scale,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power" if self.power == 2 else "magnitude",
            top_db=None,  # no clipping at X dB below peak
        )

        # Set all submodules to eval mode
        for module in self.children():
            module.eval()

    def to_vector(self, x):
        n_vectors = x.shape[-1] - self.n_frames + 1

        # skip too short clips
        if n_vectors < 1:
            return torch.empty((0, self.dims))

        # Above for loop but faster as it does not use for loop
        vectors = x.unfold(dimension=-1, size=n_vectors, step=self.frame_hop_length)
        vectors = vectors.permute(0, 3, 2, 1)
        vectors = vectors.view(x.shape[0], n_vectors, -1)
        vectors = vectors.reshape(-1, self.dims)

        return vectors

    def labels_to_vector(self, y, x):
        n_vectors = int(x.shape[0] / y[0].shape[0])
        return [
            torch.repeat_interleave(yi, n_vectors, dim=0).to(yi.dtype).to(x.device)
            for yi in y
        ]

    def forward_torch(self, x, y=None, shuffle=None):
        shuffle = shuffle if shuffle is not None else self.shuffle_vectors
        if x.dim() == 3:
            x = torch.mean(x, dim=-2, keepdim=False)

        mel_spec = self.mel_spectrogram(x)
        lmbes = self.amplitude_to_db(mel_spec)

        if self.create_vectors:
            vectors = self.to_vector(lmbes).to(x.device)
            y = self.labels_to_vector(y, vectors) if y is not None else None

            if shuffle:
                indices = torch.randperm(vectors.shape[0])
                vectors = vectors[indices]
                y = [yi[indices] for yi in y] if y is not None else None
        else:
            vectors = lmbes.reshape(x.shape[0], -1)

        return vectors, y

    def forward_librosa(self, x, y=None, shuffle=None):
        x_numpy = x.squeeze(1).cpu().numpy() if isinstance(x, torch.Tensor) else x

        dims = self.n_mels * self.n_frames

        # generate melspectrogram using librosa
        mel_spectrogram = librosa.feature.melspectrogram(
            y=x_numpy,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=self.power,
            fmax=self.fmax,
            fmin=self.fmin,
            win_length=self.win_length,
            htk=self.mel_scale == "htk",
            norm=self.mel_scale if self.mel_scale in ["slaney", "htk"] else None,
        )

        # convert melspectrogram to log mel energies
        log_mel_spectrogram = (
            20.0
            / self.power
            * np.log10(np.maximum(mel_spectrogram, sys.float_info.epsilon))
        )

        # calculate total vector size
        n_vectors = log_mel_spectrogram.shape[-1] - self.n_frames + 1

        # skip too short clips
        if n_vectors < 1:
            return np.empty((0, dims))

        # generate feature vectors by concatenating multi frames
        vectors = np.zeros((x.shape[0], n_vectors, dims))

        for k in range(log_mel_spectrogram.shape[0]):
            for t in range(self.n_frames):
                vectors[k, :, self.n_mels * t : self.n_mels * (t + 1)] = (
                    log_mel_spectrogram[k, :, t : t + n_vectors].T
                )

        vectors = torch.tensor(vectors, dtype=x.dtype, device=x.device).view(-1, dims)
        labels = self.labels_to_vector(y, vectors) if y is not None else None

        return vectors, labels

    def forward(self, x, y=None, shuffle=None):
        if self.use_librosa:
            return self.forward_librosa(x, y, shuffle)
        else:
            return self.forward_torch(x, y, shuffle)

    def test(self, x, y=None, shuffle=True):
        x_1, _ = self.forward_torch(x, y, shuffle)
        x_2, _ = self.forward_librosa(x, y, shuffle)
        print(torch.max(torch.abs(x_1 - x_2)))

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ax[0].imshow(
            x_1.cpu().numpy(),
            aspect="auto",
            origin="lower",
            interpolation="none",
            cmap="viridis",
        )
        ax[0].set_title("PyTorch Mel Spectrogram")
        ax[1].imshow(
            x_2.cpu().numpy(),
            aspect="auto",
            origin="lower",
            interpolation="none",
            cmap="viridis",
        )
        ax[1].set_title("Librosa Mel Spectrogram")
        plt.tight_layout()
        plt.show()
