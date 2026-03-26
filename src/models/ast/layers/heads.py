import torch
import torch.nn as nn

from .layer_norm import MaskTransLayerNorm

class ReconstructionHead(nn.Module):
    def __init__(self, embedding_dim, patch_size, grid_size, img_channels, num_tokens=1):
        super(ReconstructionHead, self).__init__()
        self.embedding_dim = embedding_dim
        self.patch_size = patch_size
        self.img_channels = img_channels
        self.num_tokens = num_tokens
        self.grid_size = grid_size

        self.output_dim = img_channels * patch_size**2

        # Patch Normalization
        self.patch_norm = MaskTransLayerNorm(embedding_dim)

        # Reconstruction Layers
        self.reconstruction = nn.Sequential(
            # nn.Linear(embedding_dim, embedding_dim),
            # nn.ReLU(),
            nn.Linear(embedding_dim, self.output_dim),
        )

        # Define the decoder layers
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(self.output_dim, img_channels, patch_size, patch_size),
            # nn.Sigmoid()
        )

        self.apply(self._init_weights)

    def forward(self, x):
        x_orig = x
        # Remove the cls token
        x = x[:, self.num_tokens:]

        # Normalize the patch embeddings
        x = self.patch_norm(x)

        # Pass through the reconstruction head
        x = self.reconstruction(x)
        
        # Assuming x has shape [B, L, E]
        B, L, E = x.shape
        # Reshape to (B, H, W, E)
        H, W = self.grid_size

        assert L == H * W # Assuming L = H * W

        # Reshape to (B, E, grid_height, grid_width)
        # x = x.permute(0, 2, 1).contiguous().view(B, E, H, W)
        x = x.view(B, H, W, E).permute(0, 3, 1, 2).contiguous()

        # Pass through the decoder
        x = self.decoder(x)

        return x
    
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

class ClassificationHead(nn.Module):
    def __init__(self, embedding_dim, num_classes):
        super(ClassificationHead, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Define the fully connected layer for classification
        # self.classifier = nn.Linear(embedding_dim, num_classes)
        self.classifier = nn.Sequential(
            # nn.MaxPool1d(kernel_size=kernel_size, stride=kernel_size),
            nn.Linear(embedding_dim, out_features=embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, out_features=num_classes),
            nn.Softmax(dim=-1)
        )

        self.apply(self._init_weights)

    def forward(self, x):
        # Assuming x has shape [B, L, E]
        # Mean pooling over the patch dimension (L)
        x = x.mean(dim=1)  # Resulting shape will be [B, E]

        # Pass through the fully connected layer
        logits = self.classifier(x)  # Resulting shape will be [B, num_classes]

        return logits
    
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
