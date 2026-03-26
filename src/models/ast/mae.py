import torch
import torch.nn as nn

from models.ast.utils.mask_embeeding import get_mask
from models.ast.vit import ViT


class MAE(nn.Module):
    def __init__(
        self,
        c: int,
        h: int,
        w: int,
        patch_size: int,
        n_layers_encoder: int,
        n_layers_decoder: int,
        patch_stride=None,
        encoder_embed_dim=768,
        decoder_embed_dim=512,
        use_decoder_as_decoder=False,
        mask_ratio=0.75,
        mask_type="patch",
        nhead=16,
    ):
        super().__init__()
        # Load pre-trained model
        # self.model = torchvision.models.vit_base_patch16_224(pretrained=True)

        self.input_norm = nn.BatchNorm2d(c)

        # Transformer Encoder
        self.encoder = ViT(
            c=c,
            h=h,
            w=w,
            patch_size=patch_size,
            n_layers=n_layers_encoder,
            patch_stride=patch_stride,
            embed_dim=encoder_embed_dim,
            mask_ratio=mask_ratio,
            mask_type=mask_type,
            nhead=nhead,
            vit_type="encoder",
        )

        # Project encoder embeddings to decoder embedding dimension
        self.proj = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)

        # Transformer Decoder
        self.decoder = ViT(
            c=c,
            h=h,
            w=w,
            patch_size=patch_size,
            n_layers=n_layers_decoder,
            patch_stride=patch_stride,
            embed_dim=decoder_embed_dim,
            mask_ratio=mask_ratio,
            nhead=nhead,
            vit_type="decoder",
        )

        self.img_size = self.encoder.patch_embed.img_size
        self.patch_size = patch_size
        self.grid_size = self.encoder.patch_embed.grid_size
        self.encoder_embed_dim = encoder_embed_dim
        self.decoder_embed_dim = decoder_embed_dim

        self.latent_dim = encoder_embed_dim

        self.apply(self._init_weights)

    def forward(self, x):
        x = self.input_norm(x)

        x_pad, encode_embedding, sample_index, mask_index = self.encoder.autoencoder(x)

        proj_embeeding = self.proj(encode_embedding)

        decode_embeeding = self.decoder.decoder(
            proj_embeeding, sample_index, mask_index
        )

        return x_pad, encode_embedding, mask_index, decode_embeeding

    def get_image_mask(self, mask_index):
        return get_mask(
            mask_index=mask_index,
            patch_size=self.patch_size,
            grid_size=self.grid_size,
            img_size=self.img_size,
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

        elif isinstance(m, nn.Conv2d):
            # NOTE conv was left to pytorch default in my original init
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)
