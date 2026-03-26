""" Image to Patch Embedding using Conv2d

A convolution based approach to patchifying a 2D image w/ embedding projection.

Based on the impl in https://github.com/google-research/vision_transformer and https://github.com/FlyEgle/MAE-pytorch

Hacked together by / Copyright 2020 Ross Wightman
"""
import math
import logging
import torch
import torch.nn as nn

from kornia.contrib import (
    CombineTensorPatches,
    ExtractTensorPatches,
    compute_padding,
)

from timm.models.vision_transformer import PatchEmbed

def to_2tuple(x):
    if isinstance(x, int):
        return (x, x)
    
logger = logging.getLogger(__name__)
    

class PatchEmbedding(nn.Module):
    def __init__(
            self,
            img_size:int,
            patch_size:int = 16,
            in_chans: int = 1,
            embed_dim: int = 768,
            norm_layer=None,
            flatten: bool = True,
            ):
        super(PatchEmbedding, self).__init__()
        img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        
        self.bach_norm = nn.BatchNorm2d(in_chans)
        
        pad = compute_padding(
                original_size=img_size,
                window_size=patch_size
            )
        # Change pad order
        self.pad = (pad[2], pad[3], pad[0], pad[1])

        self.padding = nn.ZeroPad2d(self.pad)

        self.img_size = (img_size[0] + self.pad[2] + self.pad[3], img_size[1] + self.pad[0] + self.pad[1])

        # Patching
        self.patch_embedding = PatchEmbed(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=self.in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
            flatten=flatten,
            strict_img_size=False,
            dynamic_img_pad=True,
        )
        w = self.patch_embedding.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # Number of patches when using non-overlapping patches
        self.num_patches = self.patch_embedding.num_patches
        self.grid_size = self.patch_embedding.grid_size
        self.patch_size = self.patch_embedding.patch_size
        
        
    def forward(self, x):
        # apply batch norm (should not be necessary)
        # x = self.bach_norm(x)

        # apply padding (can be included into patch_embedding)
        x_pad = self.padding(x) # In: B x C x H x W, Out: B x C x H+pad[2]+pad[3] x W+pad[0]+pad[1]

        # embed patches
        x = self.patch_embedding(x_pad) # B x L x P*P x C

        # check if any value is NaN
        if torch.isnan(x).any():
            logger.error("NaN values in x")

        return x, x_pad
    

class PositionEmbedding(nn.Module):
    def __init__(self, num_patches=196, d_model=768, num_tokens=0):
        super().__init__()

        # Compute the positional encodings once in log space.
        self.num_tokens = num_tokens
        assert self.num_tokens >=0, "num_tokens must be class token or no, so must 0 or 1"
        pe = nn.Parameter(torch.zeros(num_patches+self.num_tokens, d_model).float())
        pe.require_grad = False

        position = torch.arange(0, num_patches + self.num_tokens).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pos_embed = torch.zeros(pe.shape).float()
        pos_embed[:, 0::2] = torch.sin(position * div_term)
        pos_embed[:, 1::2] = torch.cos(position * div_term)

        pe.data.copy_(pos_embed.float())
        pe = pe.unsqueeze(0)
        # pe = pe.cuda()
        self.register_buffer('pe', pe)

    def __call__(self):
        return self.pe 
    

if __name__ == '__main__':
    # inputs = torch.randn(1, 3, 224,224)
    patchembed = PositionEmbedding(d_model=768, num_patchs=196, num_tokens=1)()
    print(patchembed.shape)