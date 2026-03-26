import torch 
import torch.nn as nn 
import random 
from torch.cuda.amp import autocast as autocast
from functools import partial

from torchvision.transforms import transforms
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from einops import rearrange

def get_mask(mask_index, patch_size, grid_size, img_size):
    if isinstance(patch_size, int):
        patch_size = (patch_size, patch_size)

    mask_map = torch.zeros(img_size).float()
    # reshape the h w -> n c 
    mask_map = rearrange(mask_map, '(h p1) (w p2) -> (h w) (p1 p2)', h=grid_size[0], w=grid_size[1], p1=patch_size[0], p2=patch_size[1])
    mask_index = [index-1 for index in mask_index]
    mask_map[mask_index] = 1.
    # reshape the n c -> h w
    mask_map = rearrange(mask_map, '(h w) (p1 p2) -> (h p1) (w p2)', h=grid_size[0], w=grid_size[1], p1=patch_size[0], p2=patch_size[1])

    return mask_map


def ShuffleIndex(index: list, sample_ratio: float):
    sample_list = []
    token_index = [x for x in range(1, index)]
    if len(token_index) < 4:
        raise ValueError("ipnuts must be more than 4")
    else:
        remain_length = int((1 - sample_ratio) * len(token_index))
        temp_index = token_index.copy()
        while len(temp_index) > remain_length:
            sample = random.choice(temp_index)
            sample_list.append(sample)
            temp_index.remove(sample)
        
        mask_list = [x for x in token_index if x not in sample_list]  # get the remain index not in cls token and not in sample_index
        assert len(sample_list) == int(len(token_index) * sample_ratio), "sample length must be same as the ratio!!!"
    return sample_list, mask_list 

def shuffle_slice(grid_size, sample_ratio, dim=0, num_tokens=1):
    token_index = [x for x in range(0, grid_size[dim])]
    remain_length = int((1 - sample_ratio) * len(token_index))
    temp_index = token_index.copy()
    mask_list = []
    while len(temp_index) > remain_length:
        sample = random.choice(temp_index)
        mask_list.append(sample)
        temp_index.remove(sample)

    mask = torch.ones(grid_size, dtype=torch.int)
    if dim == 0:
        mask[mask_list, :] = 0
    elif dim == 1:
        mask[:, mask_list] = 0

    # flatten
    mask_list = (mask == 0).flatten().nonzero().squeeze(1) + num_tokens
    sample_list = mask.flatten().nonzero().squeeze(1) + num_tokens

    return mask_list.numpy(), sample_list.numpy()

# def MaskEmbeeding(token_emb, mask_ratio):
#     """get the mask embeeding after patch_emb + pos_emb
#     """
#     token_length = token_emb.shape[1]
#     token_index = [x for x in range(1, token_length)]
#     # print(len(token_index))
#     mask_index, sample_index = ShuffleIndex(token_index, mask_ratio)
#     token_sample = [0] + sample_index
    
#     x = token_emb[:, token_sample, :]
#     return x, sample_index, mask_index

def random_masking(x, mask_ratio):
    """
    Perform per-sample random masking by per-sample shuffling.
    Per-sample shuffling is done by argsort random noise.
    x: [N, L, D], sequence
    """
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))
    
    noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
    
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([N, L], device=x.device)
    mask[:, :len_keep] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)

    return x_masked, mask, ids_restore      

class MaskEmbeeding(nn.Module):
    def __init__(self, mask_ratio, grid_size, tokens, type="patch"):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.grid_size = grid_size

        if type == "patch":
            self.shuffle_fn = partial(ShuffleIndex, index=grid_size[0]*grid_size[1]+tokens, sample_ratio=mask_ratio)
        elif type == "slice":
            self.shuffle_fn = partial(shuffle_slice, grid_size=grid_size, sample_ratio=mask_ratio, dim=1, num_tokens=tokens)
            

    def forward(self, token_emb):
        """get the mask embeeding after patch_emb + pos_emb
        """
        token_length = token_emb.shape[1]
        token_index = [x for x in range(1, token_length)]
        # print(len(token_index))
        mask_index, sample_index = self.shuffle_fn()
        token_sample = [0] + sample_index
        
        x = token_emb[:, token_sample, :]
        return x, sample_index, mask_index

class UnMaskEmbeeding(nn.Module):
    """get the mask embeeding from the image -> 127 to embeeding, before the position embeeding
    """
    def __init__(self, input_size, embed_dim, in_chans, patch_size, num_patches):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.kernel_size = patch_size
        self.num_patches = num_patches

        # used for mask images
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        torch.nn.init.normal_(self.mask_token, std=.02)

        raw_inputs = torch.ones((in_chans, input_size[0], input_size[1]))*127. / 255
        raw_inputs = transforms.Normalize(
            mean=torch.mean(torch.tensor(IMAGENET_DEFAULT_MEAN)),
            std=torch.mean(torch.tensor(IMAGENET_DEFAULT_STD))
            )(raw_inputs)
        raw_inputs = raw_inputs.unsqueeze(0)

        # self.raw_inputs = self.raw_inputs.cuda()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.register_buffer("raw_inputs", raw_inputs)
        
    def forward(self, x, sample_index, mask_index):
        b, _, _ = x.shape
        raw_inputs = self.raw_inputs.expand(b, -1, -1, -1)
        raw_inputs.to(x)
        decoder_embeeding = nn.Parameter(torch.zeros((b, 1 + self.num_patches, self.embed_dim)), requires_grad=False).to(x) # TODO: Is no requires grad okay?

        embeeding = self.proj(raw_inputs)  # b, c, h, w

        b, c, h, w = embeeding.shape
        patch_embeeding = embeeding.view(b, -1, c)[0, 0, :]

        decoder_embeeding[:, [0] + sample_index, :] = x
        decoder_embeeding[:, mask_index, :] = patch_embeeding.repeat(x.shape[0], len(mask_index), 1)
        
        return decoder_embeeding
    
    # def forward(self, x, sample_index, mask_index):
    #     ids_restore = mask_index
    #     mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
    #     # x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
    #     x_ = torch.cat([x, mask_tokens], dim=1)
    #     x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
    #     # x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token
    #     x = x_

    #     return x
        

if __name__ == '__main__':
    a = [x for x in range(196)]
    sample = ShuffleIndex(a, 0.75)
    print(sample)
