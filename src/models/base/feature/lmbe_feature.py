import logging

import torch
import torch.nn as nn
import torchaudio  # type: ignore

logger = logging.getLogger(__name__)


class LMBE(nn.Module):
    def __init__(
        self,
        n_frames: int,
        n_mels: int,
        frame_hop_length: int,
        frame_win_length: float,
        n_fft: int,
        hop_length: int,
        power: int,
        fmax: int,
        fmin: int,
        win_length: int,
        sr: int = 16000,
        mel_scale: str = "slaney",
        *args,
        **kwargs,
    ):
        super().__init__()
        self.training = False

        self.n_frames = n_frames
        self.n_mels = n_mels
        self.frame_hop_length = frame_hop_length
        self.frame_win_length = frame_win_length
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.power = power
        self.fmax = fmax
        self.fmin = fmin
        self.win_length = win_length
        self.sr = sr
        self.mel_scale = mel_scale

        self.create_vectors = True
        self.shuffle_vectors = True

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
        )

        # Set all submodules to eval mode
        for module in self.children():
            module.eval()

    def window_overlap(self, x, y=None, shuffle=True):
        if self.frame_win_length <= x.shape[-1] / self.sr:
            return x, y

        x = x.unfold(
            size=int(self.frame_win_length * self.sr),
            step=int(self.frame_hop_length * self.sr),
            dimension=-1,
        )
        # x = x.reshape(-1, x.shape[0], x.shape[-1])
        # switch dimensions to (frames, channels, time)
        if x.dim() == 4:
            x = x.permute(0, 2, 1, 3).contiguous()
            x = x.reshape(-1, x.shape[-2], x.shape[-1])
        elif x.dim() == 3:
            x = x.permute(1, 0, 2).contiguous()

        indices = torch.randperm(x.shape[0]) if shuffle else torch.arange(x.shape[0])

        x = x[indices]

        if y is None:
            return x, y

        n_vectors = int(x.shape[0] / y[0].shape[0])
        y = [
            torch.repeat_interleave(yi, n_vectors, dim=0).to(yi.dtype).to(x.device)
            for yi in y
        ]
        y = [yi[indices] for yi in y] if y is not None else None

        return x, y

    def forward(self, x, y=None, shuffle=True):
        if x.dim() == 3:
            x = torch.mean(x, dim=-2, keepdim=True)

        x_vec, y_vec = self.window_overlap(x, y, shuffle=shuffle)

        mel_spec = self.mel_spectrogram(x_vec)
        lmbes = self.amplitude_to_db(mel_spec)

        return lmbes, y_vec
