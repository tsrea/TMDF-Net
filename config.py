# ================= 配置文件 =================
import torch
import numpy as np
import random

CONFIG = {
    # 数据路径 (使用相对路径)
    "data_root": r"",
    "model_path": r"",
    
    # 模型参数
    "num_classes": 2,           
    "batch_size": 8,            # 减小batch_size以适配显存
    
    # 分层学习率
    # "head_lr": 5e-5,
    # "backbone_lr": 5e-7,
    # "cnn_lr": 1e-4,

    # 分层学习率 (提高以加快收敛)
    "head_lr": 2e-4,
    "backbone_lr": 2e-6,
    "cnn_lr": 5e-4,
    
    # 训练参数
    "num_epochs": 30,
    "k_folds": 5,              
    "seed": 42,                
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "max_length": 77,
    
    # 模型配置
    "unfreeze_layers": "all",  
    "img_process_mode": "clahe",
    "input_selection": {"image_indices": [1, 2, 3, 4, 5], "use_text": True},
    
    # 类别不平衡
    # "pos_weight": 2.5,
    # "focal_gamma": 2.0,
    # "pred_threshold": 0.45,

    # 类别不平衡 (优化后)
    "pos_weight": 2.0,           # 降低，避免过度偏向HSIL
    "focal_gamma": 1.5,          # 降低gamma
    "pred_threshold": 0.5,       # 恢复标准阈值
    "use_optimal_threshold": True,  # 启用动态最优阈值
    
    # 正则化
    "dropout": 0.4,
    "weight_decay": 1e-3,
    "label_smoothing": 0.1,
    
    # ====== 创新模块参数 ======
    # Dynamic Modality Gating (DMG) - 动态模态门控
    "dmg_temperature": 1.0,
    
    # Temporal Differential Attention (TDA) - 时序差分注意力
    "tda_num_heads": 8,
    
    # Uncertainty-Aware Calibration (UAC) - 不确定性感知校准
    "uac_num_samples": 5,
    
    # Cross-Modal Consistency (CMC) Loss - 跨模态一致性损失
    "cmc_weight": 0.1,
    
    # Mixup
    "use_mixup": True,
    "mixup_alpha": 0.2,
    
    # 早停
    "patience": 10,
    
    # 显存优化
    "gradient_accumulation_steps": 1,  # 梯度累积，等效 batch_size=16
}

def set_seed(seed):
    """设置随机种子确保可复现性"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# GPU加速设置
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
