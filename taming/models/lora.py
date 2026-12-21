import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

class LoRALayer(nn.Module):
    ''









    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        

        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        

        self.enabled = True
        
    def forward(self, x):
        ''








        if not self.enabled:
            return torch.zeros(x.shape[0], self.lora_B.shape[0], x.shape[2], x.shape[3], 
                             device=x.device, dtype=x.dtype)
        
        # x: (B, in_features, H, W)

        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)  # (B, in_features, H*W)
        

        # lora_A: (rank, in_features)
        # lora_B: (out_features, rank)
        result = torch.einsum('bci,ri,or->boi', x_flat, self.lora_A, self.lora_B)
        result = result.view(B, -1, H, W)
        
        result = self.dropout(result)
        return result * self.scaling
    
    def enable(self):
        ''
        self.enabled = True
        
    def disable(self):
        ''
        self.enabled = False


def add_lora_to_conv_layer(conv_layer: nn.Conv2d, rank: int = 4, alpha: float = 32.0, prefix: str = "") -> nn.Module:
    ''











    class ConvWithLoRA(nn.Module):
        def __init__(self, original_conv, lora_rank, lora_alpha, lora_prefix):
            super().__init__()
            self.original_conv = original_conv
            

            in_channels = original_conv.in_channels
            out_channels = original_conv.out_channels
            
            lora_name = f"{lora_prefix}_lora" if lora_prefix else "lora"
            setattr(self, lora_name, LoRALayer(in_channels, out_channels, lora_rank, lora_alpha))
            self.lora_name = lora_name
            
        def forward(self, x):

            conv_out = self.original_conv(x)
            

            lora_layer = getattr(self, self.lora_name)
            lora_out = lora_layer(x)
            
            return conv_out + lora_out
            
        def enable_lora(self):
            ''
            getattr(self, self.lora_name).enable()
            
        def disable_lora(self):
            ''
            getattr(self, self.lora_name).disable()
    
    return ConvWithLoRA(conv_layer, rank, alpha, prefix)


def add_lora_to_model(model: nn.Module, target_modules: list, rank: int = 4, alpha: float = 32.0, prefix: str = ""):
    ''









    def add_lora_recursive(module, module_name=""):
        for name, child in module.named_children():
            full_name = f"{module_name}.{name}" if module_name else name
            

            if name in target_modules and isinstance(child, nn.Conv2d):

                lora_prefix = f"{prefix}_{name}" if prefix else name
                new_module = add_lora_to_conv_layer(child, rank, alpha, lora_prefix)
                setattr(module, name, new_module)
                print(f"Added LoRA to {full_name} with prefix '{lora_prefix}'")
            else:

                add_lora_recursive(child, full_name)
    
    add_lora_recursive(model)


def set_model_lora_active(model: nn.Module, style_id: Optional[str] = None, active: bool = True):
    ''







    for name, module in model.named_modules():
        if hasattr(module, 'enable_lora') and hasattr(module, 'disable_lora'):

            if style_id is None or style_id in name:
                if active:
                    module.enable_lora()
                else:
                    module.disable_lora()


def get_lora_state_dict(model: nn.Module, style_id: Optional[str] = None) -> Dict[str, Any]:
    ''









    lora_state_dict = {}
    
    for name, param in model.named_parameters():
        if 'lora' in name:

            if style_id is None or style_id in name:
                lora_state_dict[name] = param.data.clone()
    
    return lora_state_dict