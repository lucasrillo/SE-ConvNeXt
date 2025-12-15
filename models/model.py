import torch.nn as nn
import timm


# Squeeze-and-Excitation block
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 1)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )
        
        nn.init.zeros_(self.fc[-2].weight) # Initialize to near-identity (output ~0.5 at start)
    
    def forward(self, x):
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c) # squeeze (global average pooling to get channel statistics)
        scale = self.fc(scale).view(b, c, 1, 1) # excitation: Two FC layers to learn channel importance
        return x * scale # scale: multiply input by learned channel weights


# Wraps a ConvNeXt block and adds SE attention after the MLP
class ConvNeXtBlockWithSE(nn.Module):
    def __init__(self, original_block, channels, se_reduction=16):
        super().__init__()
        self.block = original_block
        self.se = SEBlock(channels, se_reduction)
    
    def forward(self, x):
        shortcut = x
        
        # Original ConvNeXt forward (without residual)
        x = self.block.conv_dw(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block.norm(x)
        x = self.block.mlp(x)
        if self.block.gamma is not None:
            x = self.block.gamma * x
        x = x.permute(0, 3, 1, 2)
        
        # Add SE attention
        x = self.se(x)
        
        # Residual connection
        x = self.block.drop_path(x) + shortcut
        return x


# Creates ConvNeXt-Tiny model with SE blocks at specified stages
#    se_stages: List of 4 booleans (if True, add SE to stage i)
#    num_classes: Number of output classes (for using subset of ImageNet)
#    se_reduction: SE bottleneck reduction ratio
def create_model(se_stages, num_classes, se_reduction=16):
    model = timm.create_model('convnext_tiny.fb_in1k', pretrained=True)
    
    stage_channels = [96, 192, 384, 768]
    
    for stage_idx, use_se in enumerate(se_stages):
        if use_se:
            channels = stage_channels[stage_idx]
            stage = model.stages[stage_idx]
            
            # Wrap each block with SE
            new_blocks = nn.Sequential()
            for block in stage.blocks:
                new_blocks.append(ConvNeXtBlockWithSE(block, channels, se_reduction))
            stage.blocks = new_blocks
    
    # Change classifier for num_classes
    if num_classes != 1000:
        model.head.fc = nn.Linear(model.head.fc.in_features, num_classes)
    
    return model


# Freeze stem and first two stages
def freeze_early_stages(model):
    for param in model.stem.parameters():
        param.requires_grad = False
    for param in model.stages[0].parameters():
        param.requires_grad = False
    for param in model.stages[1].parameters():
        param.requires_grad = False


# Count total and trainable parameters
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# Count parameters in SE blocks
def count_se_params(model):
    return sum(p.numel() for m in model.modules() if isinstance(m, SEBlock) for p in m.parameters())
