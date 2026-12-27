import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
import math
import os
import numpy as np
from config import CONFIG
from ablation_config import get_ablation_variant


PRETRAINED_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    CONFIG.get('pretrained_dir', CONFIG.get('model_path', './pretrained')),
))


# ==============================================================================
# 基础CNN模块 (无SCAB)
# ==============================================================================
class SimpleCNN(nn.Module):
    def __init__(self, output_dim=512):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)


# ==============================================================================
# 空间通道注意力块 (SCAB)
# ==============================================================================
class SpatialChannelAttention(nn.Module):
    """空间-通道联合注意力模块"""
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_avg = nn.AdaptiveAvgPool2d(1)
        self.channel_max = nn.AdaptiveMaxPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
        
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel//2, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, h, w = x.size()
        avg_out = self.channel_fc(self.channel_avg(x).view(b, c))
        max_out = self.channel_fc(self.channel_max(x).view(b, c))
        channel_attn = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        x = x * channel_attn
        
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_cat = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_attn = self.spatial_conv(spatial_cat)
        x = x * spatial_attn
        return x


class LocalFeatureCNN(nn.Module):
    def __init__(self, output_dim=512):
        super().__init__()
        
        # Block 1
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
        )
        self.scab1 = SpatialChannelAttention(64)
        self.pool1 = nn.MaxPool2d(2)
        
        # Block 2
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
        )
        self.scab2 = SpatialChannelAttention(128)
        self.pool2 = nn.MaxPool2d(2)
        
        # Block 3
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
        )
        self.scab3 = SpatialChannelAttention(256)
        self.pool3 = nn.MaxPool2d(2)
        
        # Block 4
        self.layer4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.GELU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.GELU(),
        )
        self.scab4 = SpatialChannelAttention(512)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.fc = nn.Linear(512, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        x = self.pool1(self.scab1(self.layer1(x)))
        x = self.pool2(self.scab2(self.layer2(x)))
        x = self.pool3(self.scab3(self.layer3(x)))
        x = self.global_pool(self.scab4(self.layer4(x)))
        x = x.flatten(1)
        out = self.fc(x)
        return self.norm(out)


# ==============================================================================
# 时序差分注意力 (TDA)
# ==============================================================================
class TemporalDifferentialAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.diff_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        self.temporal_pos = nn.Parameter(torch.randn(1, 3, embed_dim) * 0.02)
        self.diff_pos = nn.Parameter(torch.randn(1, 2, embed_dim) * 0.02)
        
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Sigmoid()
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, T, D = x.shape
        x_pos = x + self.temporal_pos
        diff = x_pos[:, 1:, :] - x_pos[:, :-1, :]
        diff = self.diff_proj(diff) + self.diff_pos
        combined = torch.cat([x_pos, diff], dim=1)
        attn_out, _ = self.self_attn(combined, combined, combined)
        enhanced = attn_out[:, :T, :]
        gate = self.gate(torch.cat([x, enhanced], dim=-1))
        output = gate * enhanced + (1 - gate) * x
        output = self.norm1(output)
        output = output + self.dropout(self.ffn(output))
        output = self.norm2(output)
        return output


class SimpleTemporalPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.dummy = nn.Identity()
        
    def forward(self, x):
        mean_feat = x.mean(dim=1, keepdim=True).expand_as(x)
        if self.training:
            noise = torch.randn_like(mean_feat) * 0
            mean_feat = mean_feat + noise
        return mean_feat


# ==============================================================================
# 动态模态门控 (DMGN)
# ==============================================================================
class DynamicModalityGating(nn.Module):
    def __init__(self, visual_dim, text_dim, hidden_dim=256, temperature=1.0, min_gate=0.2):
        super().__init__()
        self.temperature = temperature
        self.min_gate = min_gate
        
        self.visual_scorer = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.text_scorer = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.cross_scorer = nn.Sequential(
            nn.Linear(visual_dim + text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        self.visual_enhance = nn.Sequential(
            nn.Linear(visual_dim, visual_dim),
            nn.LayerNorm(visual_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(visual_dim, visual_dim),
            nn.LayerNorm(visual_dim)
        )
        
        self.text_enhance = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.LayerNorm(text_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(text_dim, text_dim),
            nn.LayerNorm(text_dim)
        )
        
    def forward(self, visual_feat, text_feat):
        v_score = self.visual_scorer(visual_feat)
        t_score = self.text_scorer(text_feat)
        cross_input = torch.cat([visual_feat, text_feat], dim=-1)
        cross_weights = self.cross_scorer(cross_input)
        scores = torch.cat([v_score, t_score], dim=-1) + cross_weights
        gates = F.softmax(scores / self.temperature, dim=-1)
        gates = gates * (1 - 2 * self.min_gate) + self.min_gate
        v_gate, t_gate = gates[:, 0:1], gates[:, 1:2]
        visual_enhanced = visual_feat + self.visual_enhance(visual_feat)
        text_enhanced = text_feat + self.text_enhance(text_feat)
        visual_out = visual_enhanced * v_gate
        text_out = text_enhanced * t_gate
        return visual_out, text_out, gates


class SimpleModalityFusion(nn.Module):
    def __init__(self, visual_dim, text_dim):
        super().__init__()
        self.dummy = nn.Identity()
        
    def forward(self, visual_feat, text_feat):
        visual_out = visual_feat * 0.5
        text_out = text_feat * 0.5
        batch_size = visual_feat.size(0)
        device = visual_feat.device
        gates = torch.ones(batch_size, 2, device=device) * 0.5
        return visual_out, text_out, gates


# ==============================================================================
# 不确定性感知跨模态注意力 (UA-CMA)
# ==============================================================================
class UncertaintyAwareCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.uncertainty_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU(),
            nn.Linear(embed_dim // 4, 1),
            nn.Softplus()
        )
        
        self.confidence_gate = nn.Sequential(
            nn.Linear(embed_dim + 1, embed_dim),
            nn.Sigmoid()
        )
        
    def forward(self, query, key_value, return_uncertainty=False):
        B, Nq, D = query.shape
        _, Nk, _ = key_value.shape
        head_dim = D // self.num_heads
        
        Q = self.q_proj(query).view(B, Nq, self.num_heads, head_dim).transpose(1, 2)
        K = self.k_proj(key_value).view(B, Nk, self.num_heads, head_dim).transpose(1, 2)
        V = self.v_proj(key_value).view(B, Nk, self.num_heads, head_dim).transpose(1, 2)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_out = torch.matmul(attn_weights, V)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, Nq, D)
        attn_out = self.o_proj(attn_out)
        
        x = self.norm1(query + self.dropout(attn_out))
        x = self.norm2(x + self.ffn(x))
        uncertainty = self.uncertainty_head(x)
        confidence_input = torch.cat([x, uncertainty], dim=-1)
        confidence_gate = self.confidence_gate(confidence_input)
        x = x * confidence_gate + query * (1 - confidence_gate)
        x = self.norm3(x)
        
        if return_uncertainty:
            return x, uncertainty
        return x


class SimpleCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, dropout=0.2, batch_first=True)
        
    def forward(self, query, key_value, return_uncertainty=False):
        attn_out, _ = self.attn(query, key_value, key_value)
        if return_uncertainty:
            uncertainty = torch.ones(query.size(0), query.size(1), 1, device=query.device) * 0.5
            return attn_out, uncertainty
        return attn_out


# ==============================================================================
# 消融实验模型主类
# ==============================================================================
class AblationTMDFNet(nn.Module):
    def __init__(self, variant_name="full", num_classes=2, unfreeze_layers="all"):
        super().__init__()
        
        self.variant = get_ablation_variant(variant_name)
        self.variant_name = variant_name
        
        print("=" * 60)
        print(f"🧪 Building Ablation Model: {self.variant['name']}")
        print(f"   {self.variant['description']}")
        print("=" * 60)
        
        # ========== 1. Backbone (CLIP) ==========
        self.clip_model = self._load_clip_model()
        
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # ========== 2. 局部特征提取 (LHR开关) ==========
        if self.variant['use_scab']:
            self.local_cnn = LocalFeatureCNN(output_dim=512)
            print("   ✓ Lesion-aware Hierarchical Refinement (LHR)")
        else:
            self.local_cnn = SimpleCNN(output_dim=512)
            print("   ✗ Simple CNN (no LHR)")

        # ========== 3. 维度定义 ==========
        self.vit_dim = 512
        self.cnn_dim = 512
        self.fused_visual_dim = self.vit_dim + self.cnn_dim
        self.text_dim = 512
        
        # ========== 4. 时序处理 (AKE开关) ==========
        if self.variant['use_tda']:
            self.temporal_module = TemporalDifferentialAttention(
                embed_dim=self.fused_visual_dim,
                num_heads=CONFIG['tda_num_heads'],
                dropout=0.2
            )
            print("   ✓ Acetowhitening Kinetics Encoding (AKE)")
        else:
            self.temporal_module = SimpleTemporalPooling(embed_dim=self.fused_visual_dim)
            print("   ✗ Simple Temporal Pooling (no AKE)")
        
        # ========== 5. 跨模态注意力 (CCR开关) ==========
        if self.variant['use_ua_cma']:
            self.cross_attn_acetic = UncertaintyAwareCrossAttention(
                self.fused_visual_dim, num_heads=8, dropout=0.15
            )
            self.cross_attn_iodine = UncertaintyAwareCrossAttention(
                self.fused_visual_dim, num_heads=8, dropout=0.15
            )
            print("   ✓ Confidence-aware Cross-modal Reasoning (CCR)")
        else:
            self.cross_attn_acetic = SimpleCrossAttention(
                self.fused_visual_dim, num_heads=8, dropout=0.3
            )
            self.cross_attn_iodine = SimpleCrossAttention(
                self.fused_visual_dim, num_heads=8, dropout=0.3
            )
            print("   ✗ Simple Cross-Attention (no CCR)")
        
        # ========== 6. 模态融合 (HIC开关) ==========
        if self.variant['use_dmgn']:
            self.modality_gate = DynamicModalityGating(
                visual_dim=self.fused_visual_dim * 3,
                text_dim=self.text_dim,
                hidden_dim=256,
                temperature=CONFIG['dmg_temperature']
            )
            print("   ✓ Heterogeneous Information Calibration (HIC)")
        else:
            self.modality_gate = SimpleModalityFusion(
                visual_dim=self.fused_visual_dim * 3,
                text_dim=self.text_dim
            )
            print("   ✗ Simple Modality Fusion (no HIC)")
        
        # ========== 7. 主分类头 ==========
        fusion_dim = self.fused_visual_dim * 3 + self.text_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(), 
            nn.Dropout(CONFIG['dropout']),
            
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(CONFIG['dropout'] * 0.75),
            
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(CONFIG['dropout'] * 0.5),
            
            nn.Linear(128, num_classes)
        )
        print("   ✓ Main Classification Head")

        # ========== 8. 图文对比辅助任务投影头 ==========
        # 将视觉与文本特征投影到相同空间，同一病例的图文构成正样本对。
        projection_dim = CONFIG.get('contrastive_projection_dim', 256)
        self.visual_projection = nn.Sequential(
            nn.Linear(self.fused_visual_dim * 3, projection_dim),
            nn.LayerNorm(projection_dim)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(self.text_dim, projection_dim),
            nn.LayerNorm(projection_dim)
        )
        print("   ✓ Auxiliary Image-Text Contrastive Head")

        self._init_weights()
        print("=" * 60)

    def _load_clip_model(self):
        """加载CLIP模型"""
        import logging
        logging.getLogger().setLevel(logging.ERROR)
        
        local_path = os.path.join(CONFIG['model_path'], 'open_clip_pytorch_model.bin')
        abs_local_path = os.path.abspath(os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 
            local_path
        ))
        
        if os.path.exists(abs_local_path):
            print(f"   ✓ 本地权重: {abs_local_path}")
            model = open_clip.create_model('ViT-B-16', pretrained=False)
            try:
                ckpt = torch.load(abs_local_path, map_location='cpu', weights_only=False)
                if 'state_dict' in ckpt:
                    ckpt = ckpt['state_dict']
                model.load_state_dict(ckpt, strict=False)
                return model
            except Exception as e:
                print(f"   ⚠ 加载失败: {e}")
        
        try:
            model, _, _ = open_clip.create_model_and_transforms(
                'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
                cache_dir=PRETRAINED_DIR
            )
            print("   ✓ BiomedCLIP 在线加载成功")
            return model
        except:
            pass
        
        try:
            model, _, _ = open_clip.create_model_and_transforms(
                'ViT-B-16', pretrained='laion2b_s34b_b88k',
                cache_dir=PRETRAINED_DIR
            )
            return model
        except:
            pass
        
        return open_clip.create_model('ViT-B-16', pretrained=False)

    def _init_weights(self):
        # 初始化分类器、局部特征提取器和辅助任务投影头
        for module in [
            self.classifier,
            self.local_cnn,
            self.visual_projection,
            self.text_projection,
        ]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, images, input_ids):
        B, N, C, H, W = images.shape
        images_flat = images.view(-1, C, H, W)
        
        # 特征提取
        vit_out = self.clip_model.encode_image(images_flat)
        vit_feats = vit_out.view(B, N, self.vit_dim)
        
        cnn_out = self.local_cnn(images_flat)
        cnn_feats = cnn_out.view(B, N, self.cnn_dim)
        
        fused_feats = torch.cat([vit_feats, cnn_feats], dim=-1)
        # 纯净的文本特征
        text_out = self.clip_model.encode_text(input_ids)
        
        # 分支
        feat_orig = fused_feats[:, 0, :].unsqueeze(1)
        feat_acetic = fused_feats[:, 1:4, :]
        feat_iodine = fused_feats[:, 4, :].unsqueeze(1)
        
        # 时序处理
        feat_acetic_temporal = self.temporal_module(feat_acetic)

        # 跨模态注意力
        out_acetic = self.cross_attn_acetic(query=feat_orig, key_value=feat_acetic_temporal)
        out_iodine = self.cross_attn_iodine(query=feat_orig, key_value=feat_iodine)
        
        pure_acetic_feat = out_acetic.squeeze(1) 
        
        # 视觉特征拼接
        visual_concat = torch.cat([
            feat_orig.squeeze(1),
            pure_acetic_feat,    
            out_iodine.squeeze(1)
        ], dim=1)

        # 模态融合
        visual_gated, text_gated, gates = self.modality_gate(visual_concat, text_out)

        # 辅助任务：同一病例的图像与文本在共享空间中对齐。
        # 使用门控前的特征，避免辅助损失直接约束最终分类门控权重。
        v_feat = F.normalize(self.visual_projection(visual_concat), dim=-1)
        t_feat = F.normalize(self.text_projection(text_out), dim=-1)
        
        # 主分类预测
        final_vec = torch.cat([visual_gated, text_gated], dim=1)
        logits = self.classifier(final_vec)
        
        return logits, v_feat, t_feat

    def get_param_groups(self):
        groups = []
        
        clip_params = [p for p in self.clip_model.parameters() if p.requires_grad]
        if clip_params:
            groups.append({'params': clip_params, 'lr': CONFIG['backbone_lr'], 'name': 'clip'})
        
        groups.extend([
            {'params': self.local_cnn.parameters(), 'lr': CONFIG['cnn_lr'], 'name': 'cnn'},
            {'params': self.temporal_module.parameters(), 'lr': CONFIG['head_lr'], 'name': 'temporal'},
            {'params': self.cross_attn_acetic.parameters(), 'lr': CONFIG['head_lr'], 'name': 'cma_acetic'},
            {'params': self.cross_attn_iodine.parameters(), 'lr': CONFIG['head_lr'], 'name': 'cma_iodine'},
            {'params': self.modality_gate.parameters(), 'lr': CONFIG['head_lr'], 'name': 'modality_gate'},
            {'params': self.visual_projection.parameters(), 'lr': CONFIG['head_lr'], 'name': 'visual_projection'},
            {'params': self.text_projection.parameters(), 'lr': CONFIG['head_lr'], 'name': 'text_projection'},
            {'params': self.classifier.parameters(), 'lr': CONFIG['head_lr'], 'name': 'classifier'}
        ])
        
        return groups
