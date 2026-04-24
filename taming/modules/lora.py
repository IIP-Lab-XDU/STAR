import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALayer(nn.Module):
    def __init__(self, in_channels, out_channels, rank=4, alpha=1):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        
        self.down = nn.Conv2d(in_channels, rank, 1, bias=False)
        self.up = nn.Conv2d(rank, out_channels, 1, bias=False)
        

        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.down.weight, std=1/rank)

    def forward(self, x):
        return self.up(self.down(x)) * self.scale

def add_lora_to_conv_layer(conv_layer, rank=4, alpha=1, prefix=''):
    lora = LoRALayer(conv_layer.in_channels, conv_layer.out_channels, rank, alpha)

    original_weight = conv_layer.weight
    original_bias = conv_layer.bias
    original_stride = conv_layer.stride
    original_padding = conv_layer.padding
    original_dilation = conv_layer.dilation
    original_groups = conv_layer.groups

    def new_forward(x):
        base_output = F.conv2d(x, original_weight, original_bias, 
                              original_stride, original_padding, 
                              original_dilation, original_groups)
        if hasattr(conv_layer, 'active_lora') and conv_layer.active_lora:
            return base_output + lora(x)
        return base_output
    
    conv_layer.forward = new_forward
    setattr(conv_layer, 'lora', lora)
    setattr(conv_layer, 'active_lora', True)  # 默认激活LoRA
    setattr(conv_layer, 'lora_prefix', prefix)  # 保存风格前缀
    return conv_layer

def add_lora_to_model(model, target_modules=['conv1', 'conv2'], rank=4, alpha=1, prefix=''):
    modules_to_modify = []
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Conv2d):
                modules_to_modify.append((name, module))
    for name, module in modules_to_modify:
        add_lora_to_conv_layer(module, rank, alpha, prefix)
    
    return model

def set_model_lora_active(model, active=True, style_id=None):
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            if style_id is None:
                module.active_lora = active
            else:
                module.active_lora = (active and f'style_{style_id}_' in module.lora_prefix)

def get_lora_state_dict(model, style_id=None):
    state_dict = {}
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            if style_id is None or f'style_{style_id}_' in module.lora_prefix:
                state_dict[f'{name}.lora.down.weight'] = module.lora.down.weight
                state_dict[f'{name}.lora.up.weight'] = module.lora.up.weight

    return state_dict