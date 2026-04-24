import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AttributePredictor(nn.Module):
    def __init__(self, attribute_num):
        super(AttributePredictor, self).__init__()
        self.conv1 = nn.Conv2d(256, 768, kernel_size=1, stride=1, padding=0)
        self.relu = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(768, 256)  # MLP的第一层
        self.fc2 = nn.Linear(256, attribute_num)  # MLP的第二层

    def forward(self, x): # [5,256,16,16]
        x = self.conv1(x) # [5,768,16,16]
        x = self.relu(x)
        x = self.gap(x) # [5,768,1,1]
        f_p = self.flatten(x) # [5,768]
        x = self.fc1(f_p) # [5,256]
        x = self.relu(x)
        x = self.fc2(x) # [5,40]
        return f_p, x
