import logging
from functools import partial

import torch
import torch.nn as nn

from models.ast.layers.patch_embd import PatchEmbedding, PositionEmbedding
from models.ast.layers.pos_embed import get_2d_sincos_pos_embed
from models.ast.layers.weight_init import trunc_normal_
from models.ast.utils.mask_embeeding import MaskEmbeeding, UnMaskEmbeeding

logger = logging.getLogger(__name__)


class ViT(nn.Module):
    def __init__(
        self,
        c: int,
        h: int,
        w: int,
        patch_size: int,
        n_layers: int,
        nhead: int = 16,
        patch_stride=None,
        embed_dim=768,
        mask_ratio=0.75,
        embed_layer=PatchEmbedding,
        pos_embed="legacy",  # "cosine", "legacy"
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        dropout=0.1,
        qkv_bias=True,
        pool="mean",
        vit_type="encoder",
        drop_rate=0,
        mask_type="patch",
    ):
        super().__init__()
        # self.model = torchvision.models.vit_base_patch16_224(pretrained=True)

        # Attributes
        self.n_layers = n_layers

        # Patching
        self.c = c
        self.h = h
        self.w = w
        self.img_size = (self.h, self.w)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio  # 0.75
        self.nhead = nhead
        self.num_tokens = 1  # CLS token
        self.vit_type = vit_type
        self.num_features = (
            self.embed_dim
        )  # num_features for consistency with other models

        # Patch Embeddings
        self.patch_embed = embed_layer(
            img_size=self.img_size,
            patch_size=patch_size,
            in_chans=self.c,
            embed_dim=self.embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        torch.nn.init.normal_(self.cls_token, std=0.02)

        # Positional Embedding
        if pos_embed == "cosine":
            self.pos_embed = PositionEmbedding(
                self.num_patches, embed_dim, self.num_tokens
            )()
        elif pos_embed == "legacy":
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches + self.num_tokens, embed_dim),
                requires_grad=False,
            )  # + 1 for cls_token, fixed sin-cos embedding
            pos_embed = get_2d_sincos_pos_embed(
                self.pos_embed.shape[-1],
                self.patch_embed.patch_embedding.grid_size[0],
                self.patch_embed.patch_embedding.grid_size[1],
                cls_token=True,
            )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        else:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches + self.num_tokens, embed_dim)
            )

        self.pos_drop = nn.Dropout(p=drop_rate)

        # Mask Embedding
        self.mask_embed = MaskEmbeeding(
            mask_ratio, self.patch_embed.grid_size, self.num_tokens, type=mask_type
        )

        # Unmask Embedding
        if self.vit_type == "decoder":
            self.unmask_embed = UnMaskEmbeeding(
                self.patch_embed.img_size,
                embed_dim,
                self.c,
                patch_size,
                self.num_patches,
            )

        # Transformer Encoder
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.nhead,
            activation=act_layer(),
            batch_first=True,
            bias=qkv_bias,
            dropout=dropout,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=self.transformer_encoder_layer,
            num_layers=self.n_layers,
            norm=norm_layer(self.embed_dim),
            mask_check=True,
        )

        self.norm = norm_layer(self.embed_dim)

        self.pool = pool

        self.apply(self._init_weights)

    def autoencoder(self, x):
        """encoder the no mask patch embeeding with position embeeding
        Returns:
            norm_embeeding: encoder embeeding
            sample_index:   a list of token used for encoder
            mask_index      a list of token mask
        """
        # embed tokens
        x, x_pad = self.patch_embed(x)

        # add cls token for classification
        dummpy_token = self.cls_token.expand(
            x.shape[0], -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((dummpy_token, x), dim=1)
        x = x + self.pos_embed

        # mask the patchemb & posemb
        mask_patch_embeeding, sample_index, mask_index = self.mask_embed(x)
        # mask_patch_embeeding, sample_index, mask_index = random_masking(x, self.mask_ratio)

        # transformer encoder
        x = self.transformer_encoder(mask_patch_embeeding)
        norm_embeeding = self.norm(x)

        return x_pad, norm_embeeding, sample_index, mask_index

    def decoder(self, x, sample_index, mask_index):
        """decoder the all patch embeeding with the mask and position embeeding"""
        # unmask the patch embedding with the encoder embedding
        decoder_embed = self.unmask_embed(x, sample_index, mask_index)
        x = decoder_embed + self.pos_embed

        # decoder
        decoder_embeeding = self.transformer_encoder(x)
        return decoder_embeeding

    def forward_features(self, x):
        """Return the layernormalization features"""
        x, x_pad = self.patch_embed(x)
        # add cls token for classification
        cls_token = self.cls_token.expand(
            x.shape[0], -1, -1
        )  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_token, x), dim=1)

        x = self.pos_drop(x + self.pos_embed)
        x = self.transformer_encoder(x)
        x = self.norm(x)

        return x

    def forward(self, x):
        x = self.forward_features(x)

        if self.pool == "mean":
            x = x.mean(dim=1)
        elif self.pool == "cls":
            x = x[:, 0]  # cls token
        else:
            raise ValueError("pool must be 'cls' or 'mean' ")

        assert x.shape[1] == self.num_features, "outputs must be same with the features"

        return x

    def _init_weights(self, module):
        """ViT weight initialization"""
        if isinstance(module, nn.Linear):
            if hasattr(self, "num_classes") and module.out_features == self.num_classes:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            else:
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Conv2d):
            # NOTE conv was left to pytorch default in my original init
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
