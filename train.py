# ================= 训练模块 =================
import os
import sys
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score
import open_clip

from config import CONFIG, set_seed
from dataset import ColposcopyDataset, mixup_data, mixup_criterion
from model import TMDFNet
from losses import FocalLoss, CombinedLoss


class Logger:
    """日志记录器 - 同时输出到控制台和文件"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'a', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log.flush()


class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'max':
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        else:
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
                
        if self.counter >= self.patience:
            self.early_stop = True
        return self.early_stop


def get_scheduler(optimizer, num_epochs, warmup_epochs=5):
    """
    获取学习率调度器
    Warmup + Cosine Annealing
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def find_optimal_threshold(labels, probs):
    """根据Youden's J统计量找到最优分类阈值"""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j_scores = tpr - fpr  # Youden's J = Sensitivity + Specificity - 1
    best_idx = np.argmax(j_scores)
    return thresholds[best_idx]


def validate(model, loader, criterion, device):
    """验证函数 - 支持动态最优阈值"""
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(device, non_blocking=True)
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            
            with torch.amp.autocast('cuda', dtype=torch.float16):
                outputs = model(images, input_ids)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)[:, 1] 
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().float().numpy())
    
    # 动态计算最优阈值
    if CONFIG.get('use_optimal_threshold', False) and len(set(all_labels)) > 1:
        optimal_thresh = find_optimal_threshold(all_labels, all_probs)
        optimal_thresh = np.clip(optimal_thresh, 0.3, 0.7)  # 限制范围
    else:
        optimal_thresh = CONFIG['pred_threshold']
    
    # 使用最优阈值进行预测
    all_preds = [1 if p > optimal_thresh else 0 for p in all_probs]
    
    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    try: 
        auc = roc_auc_score(all_labels, all_probs)
    except: 
        auc = 0.5 
    
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    cm = confusion_matrix(all_labels, all_preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    
    pos_acc = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # HSIL召回率
    neg_acc = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # LSIL准确率
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    metrics = {
        'loss': running_loss / len(loader),
        'acc': acc * 100,
        'auc': auc,
        'f1': f1,
        'pos_acc': pos_acc * 100,
        'neg_acc': neg_acc * 100,
        'precision': precision * 100,
        'threshold': optimal_thresh,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }
    
    return metrics


def train_one_epoch(model, loader, criterion, optimizer, device, use_mixup=False):
    """训练一个epoch - 支持梯度累积以节省显存"""
    model.train()
    running_loss = 0.0
    accumulation_steps = CONFIG.get('gradient_accumulation_steps', 1)
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(loader):
        images = batch['images'].to(device, non_blocking=True)
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda', dtype=torch.float16):  # 使用fp16代替bf16节省显存
            if use_mixup and np.random.random() > 0.5:
                B, N, C, H, W = images.shape
                images_flat = images.view(B, -1)
                mixed_images, labels_a, labels_b, lam = mixup_data(
                    images_flat, labels, CONFIG['mixup_alpha']
                )
                images = mixed_images.view(B, N, C, H, W)
                
                outputs = model(images, input_ids)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(images, input_ids)
                loss = criterion(outputs, labels)
        
        # 梯度累积
        loss = loss / accumulation_steps
        loss.backward()
        
        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        running_loss += loss.item() * accumulation_steps
    
    # 处理最后不足accumulation_steps的batch
    if (batch_idx + 1) % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        
    return running_loss / len(loader)


def train_fold(fold, train_idx, val_idx, full_dataset, all_labels, tokenizer, device):
    """训练单个fold"""
    print(f"\n{'='*15} Fold {fold+1}/{CONFIG['k_folds']} {'='*15}")
    
    # 创建数据集
    train_ds_base = ColposcopyDataset(
        CONFIG['data_root'], tokenizer, mode='train', 
        process_mode=CONFIG['img_process_mode'], 
        selection=CONFIG['input_selection']
    )
    val_ds_base = ColposcopyDataset(
        CONFIG['data_root'], tokenizer, mode='val', 
        process_mode=CONFIG['img_process_mode'],
        selection=CONFIG['input_selection']
    )
    
    train_ds = torch.utils.data.Subset(train_ds_base, train_idx)
    val_ds = torch.utils.data.Subset(val_ds_base, val_idx)
    
    # 计算类别权重
    y_train_labels = [all_labels[i] for i in train_idx]
    class_counts = [y_train_labels.count(0), y_train_labels.count(1)]
    print(f"训练集分布: LSIL={class_counts[0]}, HSIL={class_counts[1]}")
    
    # 加权采样器
    weights = [1.0/class_counts[0] if l==0 else 1.0/class_counts[1] for l in y_train_labels]
    sampler = WeightedRandomSampler(torch.DoubleTensor(weights), len(weights), replacement=True)
    
    # DataLoader
    train_loader = DataLoader(
        train_ds, batch_size=CONFIG['batch_size'], 
        sampler=sampler, shuffle=False, 
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG['batch_size'], 
        shuffle=False, num_workers=4, pin_memory=True
    )
    
    # 创建模型 - TMDFNet
    model = TMDFNet(num_classes=CONFIG['num_classes']).to(device)
    
    # 优化器 - 使用分层学习率
    optimizer = torch.optim.AdamW(
        model.get_param_groups(), 
        weight_decay=CONFIG['weight_decay']
    )
    
    # 学习率调度器
    scheduler = get_scheduler(optimizer, CONFIG['num_epochs'], warmup_epochs=5)
    
    # 损失函数 - 组合损失
    class_weight = torch.tensor([1.0, CONFIG['pos_weight']]).to(device)
    criterion = CombinedLoss(
        alpha=class_weight,
        gamma=CONFIG['focal_gamma'],
        ce_weight=0.5,
        focal_weight=0.5,
        label_smoothing=CONFIG['label_smoothing']
    )
    
    # 早停
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='max')
    
    best_auc = 0.0
    best_metrics = None
    
    for epoch in range(CONFIG['num_epochs']):
        start = time.time()
        
        # 训练
        t_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, 
            use_mixup=CONFIG['use_mixup']
        )
        
        # 验证
        metrics = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        # 打印结果 (包含最优阈值)
        lr = optimizer.param_groups[0]['lr']
        thresh = metrics.get('threshold', CONFIG['pred_threshold'])
        print(f"Ep[{epoch+1:02d}] Loss:{t_loss:.3f} | "
              f"Acc:{metrics['acc']:.1f}% (HSIL:{metrics['pos_acc']:.1f} LSIL:{metrics['neg_acc']:.1f}) | "
              f"AUC:{metrics['auc']:.3f} F1:{metrics['f1']:.3f} | "
              f"Th:{thresh:.2f} LR:{lr:.2e} | {time.time()-start:.1f}s")
        
        # 保存最佳模型
        if metrics['auc'] > best_auc:
            best_auc = metrics['auc']
            best_metrics = metrics.copy()
            # 可以在这里保存模型checkpoint
        
        # 早停检查
        if early_stopping(metrics['auc']):
            print(f"⏹️ 早停触发，最佳AUC: {best_auc:.3f}")
            break
    
    print(f"🏆 Fold {fold+1} Best: AUC={best_auc:.3f}, Acc={best_metrics['acc']:.1f}%, "
          f"HSIL召回={best_metrics['pos_acc']:.1f}%, LSIL准确={best_metrics['neg_acc']:.1f}%")
    
    return best_auc, best_metrics


def main():
    """主函数"""
    # 设置日志
    log_dir = os.path.join(os.path.dirname(__file__), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'train_{timestamp}.log')
    sys.stdout = Logger(log_file)
    
    print(f"{'='*60}")
    print(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"日志保存路径: {log_file}")
    print(f"{'='*60}\n")
    
    set_seed(CONFIG['seed'])
    device = CONFIG['device']
    
    if torch.cuda.is_available():
        print(f"🔥 设备: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ 使用CPU训练")
    
    # 加载tokenizer - 使用 open_clip 内置的 tokenizer
    print(f"  ✓ 使用 open_clip.get_tokenizer()")
    tokenizer = open_clip.get_tokenizer('ViT-B-16')
    
    # 加载完整数据集获取标签
    full_dataset = ColposcopyDataset(CONFIG['data_root'], tokenizer, mode='val')
    if len(full_dataset) == 0:
        print("❌ 数据集为空，请检查路径")
        return

    # K折交叉验证
    kfold = StratifiedKFold(
        n_splits=CONFIG['k_folds'], 
        shuffle=True, 
        random_state=CONFIG['seed']
    )
    all_labels = full_dataset.get_labels()
    
    print(f"\n📊 数据集统计:")
    print(f"   总样本数: {len(all_labels)}")
    print(f"   LSIL: {all_labels.count(0)}, HSIL: {all_labels.count(1)}")
    print(f"   不平衡比例: 1:{all_labels.count(0)/max(1, all_labels.count(1)):.1f}")
    
    # 存储结果
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(full_dataset, all_labels)):
        best_auc, best_metrics = train_fold(
            fold, train_idx, val_idx, full_dataset, all_labels, tokenizer, device
        )
        fold_results.append({
            'fold': fold + 1,
            'auc': best_auc,
            'acc': best_metrics['acc'],
            'pos_acc': best_metrics['pos_acc'],
            'neg_acc': best_metrics['neg_acc'],
            'f1': best_metrics['f1']
        })
    
    # 打印最终结果
    print(f"\n{'='*25} 最终结果 {'='*25}")
    print(f"{'Fold':<6} {'AUC':<8} {'Acc':<8} {'HSIL召回':<10} {'LSIL准确':<10} {'F1':<8}")
    print("-" * 55)
    
    for r in fold_results:
        print(f"{r['fold']:<6} {r['auc']:.3f}    {r['acc']:.1f}%    "
              f"{r['pos_acc']:.1f}%      {r['neg_acc']:.1f}%      {r['f1']:.3f}")
    
    # 平均值
    avg_auc = np.mean([r['auc'] for r in fold_results])
    avg_acc = np.mean([r['acc'] for r in fold_results])
    avg_pos = np.mean([r['pos_acc'] for r in fold_results])
    avg_neg = np.mean([r['neg_acc'] for r in fold_results])
    avg_f1 = np.mean([r['f1'] for r in fold_results])
    
    std_auc = np.std([r['auc'] for r in fold_results])
    
    print("-" * 55)
    print(f"{'Avg':<6} {avg_auc:.3f}    {avg_acc:.1f}%    {avg_pos:.1f}%      {avg_neg:.1f}%      {avg_f1:.3f}")
    print(f"\n🎯 平均 AUC: {avg_auc:.3f} ± {std_auc:.3f}")
    print(f"🎯 平均 Accuracy: {avg_acc:.1f}%")


if __name__ == "__main__":
    main()
