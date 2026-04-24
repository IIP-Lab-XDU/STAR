# # https://github.com/kkaryl/AI6126-Advanced_Computer_Vision/blob/master/project_1/src/losses/FocalLoss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# from typing import Optional

# #References:
# #https://github.com/kornia/kornia/blob/master/kornia/losses/focal.py
# #https://github.com/zhezh/focalloss/blob/master/focalloss.py
# #https://www.kaggle.com/jimitshah777/bilinear-efficientnet-focal-loss-label-smoothing

# __all__ = ['FocalLossLS']

# def focal_loss_ls(
#         pred: torch.Tensor,
#         target: torch.Tensor,
#         alpha: float,
#         gamma: float = 2.0,
#         reduction: str = 'none',
#         ls: float = 0.1,
#         classes: int = 2,
#         eps: float = 1e-8) -> torch.Tensor:
#     """Function that computes Focal loss with Label Smoothing.
#     """
#     if not torch.is_tensor(pred):
#         raise TypeError("Pred type is not a torch.Tensor. Got {}"
#                         .format(type(pred)))

#     if not len(pred.shape) >= 2:
#         raise ValueError("Invalid pred shape, we expect BxCx*. Got: {}"
#                          .format(pred.shape))

#     if pred.size(0) != target.size(0):
#         raise ValueError('Expected pred batch_size ({}) to match target batch_size ({}).'
#                          .format(pred.size(0), target.size(0)))

#     n = pred.size(0)
#     out_size = (n,) + pred.size()[2:]
#     if target.size()[1:] != pred.size()[2:]:
#         raise ValueError('Expected target size {}, got {}'.format(
#             out_size, target.size()))

#     if not pred.device == target.device:
#         raise ValueError(
#             "pred and target must be in the same device. Got: {} and {}" .format(
#                 pred.device, target.device))
    
#     # compute softmax over the classes axis
#     pred_soft: torch.Tensor = F.softmax(pred, dim=1) + eps
        
#     # new: label smoothing
#     if ls > 0:
#         pred_ls = (1 - ls) * pred_soft + ls / classes
#         pred_soft = torch.clamp(pred_ls, eps, 1.0-eps)    

#     # create the labels one hot tensor
#     target_one_hot: torch.Tensor = one_hot(
#         target, num_classes=pred.shape[1],
#         device=pred.device, dtype=pred.dtype)

#     # compute the actual focal loss
#     weight = torch.pow(-pred_soft + 1., gamma)

#     focal = -alpha * weight * torch.log(pred_soft)
#     loss_tmp = torch.sum(target_one_hot * focal, dim=1)

#     if reduction == 'none':
#         loss = loss_tmp
#     elif reduction == 'mean':
#         loss = torch.mean(loss_tmp)
#     elif reduction == 'sum':
#         loss = torch.sum(loss_tmp)
#     else:
#         raise NotImplementedError("Invalid reduction mode: {}"
#                                   .format(reduction))
#     return loss

# class FocalLossLS(nn.Module):
#     """Criterion that computes Focal loss.
#     Arguments:
#         alpha (float): Weighting factor :math:`\alpha \in [0, 1]`.
#         gamma (float): Focusing parameter :math:`\gamma >= 0`.
#         reduction (str, optional): Specifies the reduction to apply to the
#          output: ‘none’ | ‘mean’ | ‘sum’. ‘none’: no reduction will be applied,
#          ‘mean’: the sum of the output will be divided by the number of elements
#          in the output, ‘sum’: the output will be summed. Default: ‘none’.
#     Shape:
#         - Pred: (N, C, *) where C = number of classes.
#         - Target: (N, *)
#     References:
#         [1] https://arxiv.org/abs/1708.02002
#     """
#     def __init__(self, alpha: float, gamma: float = 2.0,
#                  reduction: str = 'none', ls:float = 0.1, classes: int = 2) -> None:
#         super(FocalLossLS, self).__init__()
#         if ls > 0:
#             self.name = 'FLLS'
#         else:
#             self.name = 'FL'
#         self.alpha: float = alpha
#         self.gamma: float = gamma
#         self.reduction: str = reduction
#         self.ls: float = ls
#         self.classes: int = classes
#         self.eps: float = 1e-8
        
#     def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
#         return focal_loss_ls(pred, target, self.alpha, self.gamma, self.reduction, self.ls, self.classes, self.eps)
    
# def one_hot(labels: torch.Tensor,
#             num_classes: int,
#             device: Optional[torch.device] = None,
#             dtype: Optional[torch.dtype] = None,
#             eps: Optional[float] = 1e-6) -> torch.Tensor:
#     """Converts an integer label x-D tensor to a one-hot (x+1)-D tensor.
#     Args:
#         labels (torch.Tensor) : tensor with labels of shape :math:`(N, *)`,
#                                 where N is batch size. Each value is an integer
#                                 representing correct classification.
#         num_classes (int): number of classes in labels.
#         device (Optional[torch.device]): the desired device of returned tensor.
#          Default: if None, uses the current device for the default tensor type
#          (see torch.set_default_tensor_type()). device will be the CPU for CPU
#          tensor types and the current CUDA device for CUDA tensor types.
#         dtype (Optional[torch.dtype]): the desired data type of returned
#          tensor. Default: if None, infers data type from values.
#     Returns:
#         torch.Tensor: the labels in one hot tensor of shape (N, C, *),
#     """
#     if not torch.is_tensor(labels):
#         raise TypeError("Input labels type is not a torch.Tensor. Got {}"
#                         .format(type(labels)))
#     if not labels.dtype == torch.int64:
#         raise ValueError(
#             "labels must be of the same dtype torch.int64. Got: {}" .format(
#                 labels.dtype))
#     if num_classes < 1:
#         raise ValueError("The number of classes must be bigger than one."
#                          " Got: {}".format(num_classes))
#     shape = labels.shape
#     one_hot = torch.zeros(shape[0], num_classes, *shape[1:],
#                           device=device, dtype=dtype)
#     return one_hot.scatter_(1, labels.unsqueeze(1), 1.0) + eps



#     # -*- coding: utf-8 -*-



# # @Author  : LG
# from torch import nn
# import torch
# from torch.nn import functional as F

# class focal_loss(nn.Module):
#     def __init__(self, alpha=None, gamma=2, num_classes = 3, size_average=True):
#         """
#         focal_loss损失函数, -α(1-yi)**γ *ce_loss(xi,yi)
#         步骤详细的实现了 focal_loss损失函数.
#         :param alpha:   阿尔法α,类别权重.      当α是列表时,为各类别权重,当α为常数时,类别权重为[α, 1-α, 1-α, ....],常用于 目标检测算法中抑制背景类 , retainnet中设置为0.25
#         :param gamma:   伽马γ,难易样本调节参数. retainnet中设置为2
#         :param num_classes:     类别数量
#         :param size_average:    损失计算方式,默认取均值
#         """
#         super(focal_loss,self).__init__()
#         self.size_average = size_average
#         if alpha is None:
#             self.alpha = torch.ones(num_classes)
#         elif isinstance(alpha,list):
#             assert len(alpha)==num_classes   # α可以以list方式输入,size:[num_classes] 用于对不同类别精细地赋予权重
#             self.alpha = torch.Tensor(alpha)
#         else:
#             assert alpha<1   #如果α为一个常数,则降低第一类的影响,在目标检测中第一类为背景类
#             self.alpha = torch.zeros(num_classes)
#             self.alpha[0] += alpha
#             self.alpha[1:] += (1-alpha) # α 最终为 [ α, 1-α, 1-α, 1-α, 1-α, ...] size:[num_classes]

#         self.gamma = gamma
        
#         print('Focal Loss:')
#         print('    Alpha = {}'.format(self.alpha))
#         print('    Gamma = {}'.format(self.gamma))
        
#     def forward(self, preds, labels):
#         """
#         focal_loss损失计算
#         :param preds:   预测类别. size:[B,N,C] or [B,C]    分别对应与检测与分类任务, B 批次, N检测框数, C类别数
#         :param labels:  实际类别. size:[B,N] or [B]
#         :return:
#         """
#         # assert preds.dim()==2 and labels.dim()==1
#         preds = preds.view(-1,preds.size(-1))
#         alpha = self.alpha.to(preds.device)
#         preds_logsoft = F.log_softmax(preds, dim=1) # log_softmax
#         preds_softmax = torch.exp(preds_logsoft)    # softmax

#         preds_softmax = preds_softmax.gather(1,labels.view(-1,1))   # 这部分实现nll_loss ( crossempty = log_softmax + nll )
#         preds_logsoft = preds_logsoft.gather(1,labels.view(-1,1))
#         alpha = self.alpha.gather(0,labels.view(-1))
#         loss = -torch.mul(torch.pow((1-preds_softmax), self.gamma), preds_logsoft)  # torch.pow((1-preds_softmax), self.gamma) 为focal loss中 (1-pt)**γ

#         loss = torch.mul(alpha, loss.t())
#         if self.size_average:
#             loss = loss.mean()
#         else:
#             loss = loss.sum()
#         return loss
    
# ### https://github.com/AiArt-Gao/ESGAR/blob/main/models/swin.py
# class BCE_loss(nn.Module):
#     def __init__(self,
#                 target_threshold=None,
#                 type=None,
#                 cls_num=None,
#                 reduction='mean',
#                 pos_weight=None):
#         super(BCE_loss, self).__init__()
#         self.lam = 1.
#         self.K = 1.
#         self.smoothing = 0.
#         self.target_threshold = target_threshold
#         self.weight = None
#         self.pi = None
#         self.reduction = reduction
#         self.register_buffer('pos_weight', pos_weight)

#         if type == 'Bal':
#             self._cal_bal_pi(cls_num)

#     def _cal_bal_pi(self, cls_num):
#         cls_num = torch.Tensor(cls_num)
#         self.pi = cls_num / torch.sum(cls_num)

#     def _cal_cb_weight(self, args):
#         eff_beta = 0.9999
#         effective_num = 1.0 - np.power(eff_beta, args.cls_num)
#         per_cls_weights = (1.0 - eff_beta) / np.array(effective_num)
#         per_cls_weights = per_cls_weights / np.sum(per_cls_weights) * len(args.cls_num)
#         self.weight = torch.FloatTensor(per_cls_weights).to(args.device)

#     def _bal_sigmod_bias(self, x):
#         pi = self.pi.to(x.device)
#         bias = torch.log(pi) - torch.log(1-pi)
#         x = x + self.K * bias
#         return x

#     def _neg_reg(self, labels, logits, weight=None):
#         if weight == None:
#             weight = torch.ones_like(labels).to(logits.device)
#         pi = self.pi.to(logits.device)
#         bias = torch.log(pi) - torch.log(1-pi)
#         logits = logits * (1 - labels) * self.lam + logits * labels # neg + pos
#         logits = logits + self.K * bias
#         weight = weight / self.lam * (1 - labels) + weight * labels # neg + pos
#         return logits, weight

#     def _one_hot(self, x, target):
#         num_classes = x.shape[-1]
#         off_value = self.smoothing / num_classes
#         on_value = 1. - self.smoothing + off_value
#         target = target.long().view(-1, 1)
#         target = torch.full((target.size()[0], num_classes),
#             off_value, device=x.device,
#             dtype=x.dtype).scatter_(1, target, on_value)
#         return target

#     def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
#         assert x.shape[0] == target.shape[0]
#         if target.shape != x.shape:
#             target = self._one_hot(x, target)
#         if self.target_threshold is not None:
#             target = target.gt(self.target_threshold).to(dtype=target.dtype)
#         weight = self.weight
#         if self.pi != None: x = self._bal_sigmod_bias(x)
#         # if self.lam != None:
#         #     x, weight = self._neg_reg(target, x)
#         C = x.shape[-1] # + log C
#         return C * F.binary_cross_entropy_with_logits(
#                     x, target, weight, self.pos_weight,
#                     reduction=self.reduction)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.weight)(inputs, targets)  # 使用交叉熵损失函数计算基础损失
        pt = torch.exp(-ce_loss)  # 计算预测的概率
        focal_loss = (1 - pt) ** self.gamma * ce_loss  # 根据Focal Loss公式计算Focal Loss
        return focal_loss
