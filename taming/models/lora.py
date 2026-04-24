import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

class LoRALayer(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 层实现
    
    Args:
        in_features: 输入特征维度
        out_features: 输出特征维度  
        rank: LoRA的秩，控制低秩分解的维度
        alpha: LoRA的缩放因子
        dropout: dropout概率
    """
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA的两个低秩矩阵
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # 用于控制LoRA是否激活
        self.enabled = True
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, in_features, height, width)
            
        Returns:
            LoRA的输出，形状为 (batch_size, out_features, height, width)
        """
        if not self.enabled:
            return torch.zeros(x.shape[0], self.lora_B.shape[0], x.shape[2], x.shape[3], 
                             device=x.device, dtype=x.dtype)
        
        # x: (B, in_features, H, W)
        # 将空间维度展平进行矩阵运算
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)  # (B, in_features, H*W)
        
        # LoRA计算: x @ A^T @ B^T
        # lora_A: (rank, in_features)
        # lora_B: (out_features, rank)
        result = torch.einsum('bci,ri,or->boi', x_flat, self.lora_A, self.lora_B)
        result = result.view(B, -1, H, W)  # 恢复空间维度
        
        result = self.dropout(result)
        return result * self.scaling
    
    def enable(self):
        """启用LoRA层"""
        self.enabled = True
        
    def disable(self):
        """禁用LoRA层"""
        self.enabled = False


def add_lora_to_conv_layer(conv_layer: nn.Conv2d, rank: int = 4, alpha: float = 32.0, prefix: str = "") -> nn.Module:
    """
    为卷积层添加LoRA适配器
    
    Args:
        conv_layer: 原始卷积层
        rank: LoRA秩
        alpha: LoRA缩放因子
        prefix: LoRA层名称前缀
        
    Returns:
        包含LoRA的新模块
    """
    class ConvWithLoRA(nn.Module):
        def __init__(self, original_conv, lora_rank, lora_alpha, lora_prefix):
            super().__init__()
            self.original_conv = original_conv
            
            # 创建LoRA层
            in_channels = original_conv.in_channels
            out_channels = original_conv.out_channels
            
            lora_name = f"{lora_prefix}_lora" if lora_prefix else "lora"
            setattr(self, lora_name, LoRALayer(in_channels, out_channels, lora_rank, lora_alpha))
            self.lora_name = lora_name
            
        def forward(self, x):
            # 原始卷积输出
            conv_out = self.original_conv(x)
            
            # LoRA输出
            lora_layer = getattr(self, self.lora_name)
            lora_out = lora_layer(x)
            
            return conv_out + lora_out
            
        def enable_lora(self):
            """启用LoRA"""
            getattr(self, self.lora_name).enable()
            
        def disable_lora(self):
            """禁用LoRA"""
            getattr(self, self.lora_name).disable()
    
    return ConvWithLoRA(conv_layer, rank, alpha, prefix)


def add_lora_to_model(model: nn.Module, target_modules: list, rank: int = 4, alpha: float = 32.0, prefix: str = ""):
    """
    为模型中的指定模块添加LoRA
    
    Args:
        model: 目标模型
        target_modules: 目标模块名称列表，如 ['conv1', 'conv2']
        rank: LoRA秩
        alpha: LoRA缩放因子
        prefix: LoRA层名称前缀
    """
    def add_lora_recursive(module, module_name=""):
        for name, child in module.named_children():
            full_name = f"{module_name}.{name}" if module_name else name
            
            # 检查是否是目标模块
            if name in target_modules and isinstance(child, nn.Conv2d):
                # 替换为带LoRA的版本
                lora_prefix = f"{prefix}_{name}" if prefix else name
                new_module = add_lora_to_conv_layer(child, rank, alpha, lora_prefix)
                setattr(module, name, new_module)
                print(f"Added LoRA to {full_name} with prefix '{lora_prefix}'")
            else:
                # 递归处理子模块
                add_lora_recursive(child, full_name)
    
    add_lora_recursive(model)


def set_model_lora_active(model: nn.Module, style_id: Optional[str] = None, active: bool = True):
    """
    设置模型中LoRA层的激活状态
    
    Args:
        model: 目标模型
        style_id: 风格ID，如果为None则影响所有LoRA层
        active: 是否激活
    """
    for name, module in model.named_modules():
        if hasattr(module, 'enable_lora') and hasattr(module, 'disable_lora'):
            # 检查是否匹配指定的风格ID
            if style_id is None or style_id in name:
                if active:
                    module.enable_lora()
                else:
                    module.disable_lora()


def get_lora_state_dict(model: nn.Module, style_id: Optional[str] = None) -> Dict[str, Any]:
    """
    获取模型中LoRA参数的状态字典
    
    Args:
        model: 目标模型
        style_id: 风格ID，如果为None则获取所有LoRA参数
        
    Returns:
        LoRA参数的状态字典
    """
    lora_state_dict = {}
    
    for name, param in model.named_parameters():
        if 'lora' in name:
            # 如果指定了style_id，只获取匹配的参数
            if style_id is None or style_id in name:
                lora_state_dict[name] = param.data.clone()
    
    return lora_state_dict