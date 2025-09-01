import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mednext import EncoderBlock, UpBlock, InputBlock, OutputBlock


class ModalityEncoderDecoder(nn.Module):
    """改进的单一模态3D CNN编码器，输出特征和attention map"""

    def __init__(self, 
                 num_diagnoses = 32,
                num_blocks=[3,3,6,3],    # [3,3,9,3]
                hidden_dims=[64,128,256,512], # [96,192,384,768]
                image_dim='3d',  # 3d/2d
                do_res=True,
                grn = False,
                drop_rate = 0.1,
                diagnose_dim = 512):
        super().__init__()
        
        self.depth=len(num_blocks)

        # Encoder pathway
        # input block
        # 厚层3D
        kernel_size = (2, 4, 4)
        self.encoder_blocks = nn.ModuleList([InputBlock(in_channels=1, 
                                                        out_channels=hidden_dims[0],
                                                        num_block=num_blocks[0],
                                                        dim=image_dim,
                                                        do_res=do_res,
                                                        grn=grn,
                                                        drop_rate=drop_rate,
                                                        kernel_size=kernel_size)])
        
        for i in range(1,self.depth):
            self.encoder_blocks.append(EncoderBlock(in_channels=hidden_dims[i-1],
                                                    out_channels=hidden_dims[i],
                                                    num_block=num_blocks[i],
                                                    dim=image_dim,
                                                    do_res=do_res,
                                                    grn=grn,
                                                    drop_rate=drop_rate,
                                                    kernel_size=kernel_size))
            
        # Decoder pathway for attention maps
        self.decoder_blocks=nn.ModuleList()
        for i in range(self.depth-1,0,-1):
            self.decoder_blocks.append(UpBlock(in_channels=hidden_dims[i],
                                               out_channels=hidden_dims[i-1],
                                               dim=image_dim,
                                               kernel_size=kernel_size))
        # output block
        # 厚层3D
        self.decoder_blocks.append(OutputBlock(in_channels=hidden_dims[0],
                                                out_channels=num_diagnoses,
                                                dim=image_dim,
                                                kernel_size=kernel_size))
            

        # Multi-head feature generation
        feature_dim = hidden_dims[-1]
        self.feature_heads = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                nn.Flatten(),
                nn.Linear(feature_dim, diagnose_dim)
            ) for _ in range(num_diagnoses)
        ])

        
    def forward(self, x, training=False):
        # encoding...
        # 保存编码器中间特征用于skip connection
        encoder_features = []
        for block in self.encoder_blocks:
            x = block(x,training)
            encoder_features.append(x)

        # 生成每个诊断的特征
        diagnosis_features = []
        for head in self.feature_heads:
            diagnosis_features.append(head(encoder_features[-1]))
        diagnosis_features = torch.stack(
            diagnosis_features, dim=1)  # [B, M, 512]

        # decoding...
        # skip connection
        attention_maps = []
        x = encoder_features[-1]
        for i, decoder_block in enumerate(self.decoder_blocks):
            x = decoder_block(x)
            if i < len(self.decoder_blocks) - 1:
                x = x + encoder_features[-(i+2)]

        # M条诊断的attention map
        attention_maps=F.sigmoid(x)  # [B, M, D, H, W]

        return diagnosis_features, attention_maps

class ModalityEncoder(nn.Module):
    """改进的单一模态3D CNN编码器，输出特征和attention map"""

    def __init__(self, 
                 num_diagnoses = 32,
                num_blocks=[3,3,6,3],    # [3,3,9,3]
                hidden_dims=[64,128,256,512], # [96,192,384,768]
                image_dim='3d',  # 3d/2d
                do_res=True,
                grn = False,
                drop_rate = 0.1,
                diagnose_dim = 512):
        super().__init__()
        
        self.depth=len(num_blocks)

        # Encoder pathway
        # input block
        # 厚层3D
        kernel_size = (2, 4, 4)
        self.encoder_blocks = nn.ModuleList([InputBlock(in_channels=1, 
                                                        out_channels=hidden_dims[0],
                                                        num_block=num_blocks[0],
                                                        dim=image_dim,
                                                        do_res=do_res,
                                                        grn=grn,
                                                        drop_rate=drop_rate,
                                                        kernel_size=kernel_size)])
        
        for i in range(1,self.depth):
            self.encoder_blocks.append(EncoderBlock(in_channels=hidden_dims[i-1],
                                                    out_channels=hidden_dims[i],
                                                    num_block=num_blocks[i],
                                                    dim=image_dim,
                                                    do_res=do_res,
                                                    grn=grn,
                                                    drop_rate=drop_rate,
                                                    kernel_size=kernel_size))
        
        # Multi-head feature generation
        feature_dim = hidden_dims[-1]
        self.feature_heads = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                nn.Flatten(),
                nn.Linear(feature_dim, diagnose_dim)
            ) for _ in range(num_diagnoses)
        ])

        
    def forward(self, x, training=False):
        # encoding...
        # 保存编码器中间特征用于skip connection
        encoder_features = []
        for block in self.encoder_blocks:
            x = block(x,training)
            encoder_features.append(x)

        # 生成每个诊断的特征
        diagnosis_features = []
        for head in self.feature_heads:
            diagnosis_features.append(head(encoder_features[-1]))
        diagnosis_features = torch.stack(
            diagnosis_features, dim=1)  # [B, M, 512]

        return diagnosis_features


class ModalityFusion(nn.Module):
    """改进的多模态特征融合模块，输出模态重要性概率"""

    def __init__(self, diagnose_dim=512, num_modalities=5, num_diagnoses=10):
        super().__init__()
        self.num_diagnoses = num_diagnoses

        # 多头注意力融合
        self.attention = nn.MultiheadAttention(diagnose_dim, num_heads=8)
        self.norm = nn.LayerNorm(diagnose_dim)

        # 模态重要性预测
        self.modality_importance = nn.Sequential(
            nn.Linear(diagnose_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_modalities),
            nn.Sigmoid()
        )

        # 诊断特征生成
        self.diagnosis_projection = nn.Sequential(
            nn.Linear(diagnose_dim * num_modalities, diagnose_dim),
            nn.LayerNorm(diagnose_dim)
        )

    def forward(self, modality_features):
        # modality_features: [batch_size, num_diagnoses, num_modalities, feature_dim]
        B, M, N, D = modality_features.shape

        # 重塑特征进行注意力计算
        features = modality_features.view(B*M, N, D)
        attn_out, _ = self.attention(features, features, features)
        attn_out = self.norm(attn_out + features)

        # 预测每个诊断的模态重要性
        modality_probs = []
        for i in range(self.num_diagnoses):
            diag_features = attn_out[i::self.num_diagnoses]  # 提取每个诊断的特征
            importance = self.modality_importance(
                diag_features.mean(dim=1))  # [B, N]
            modality_probs.append(importance)
            # attn_out[i::self.num_diagnoses]=diag_features*importance.unsqueeze(-1)
        modality_probs = torch.stack(modality_probs, dim=1)  # [B, M, N]

        # 生成最终的诊断特征
        fused = attn_out.view(B, M, -1)
        diagnosis_features = self.diagnosis_projection(fused)  # [B, M, D]

        return diagnosis_features, modality_probs

class MRConvNeXt(nn.Module):
    """多模态CNN Encoder"""

    def __init__(self, 
                 num_diagnoses = 32,
                num_modalities = 4,
                num_blocks=[3,3,6,3],
                hidden_dims=[64,128,256,512], # [96,192,384,768]
                image_dim='3d',  # 3d/2d
                do_res=True,
                grn = False,
                drop_rate = 0.1,
                diagnose_dim = 512):
        super().__init__()
        

        # 图像模态编码器
        self.modality_encoders = nn.ModuleList([
            ModalityEncoder(num_diagnoses,
                            num_blocks,
                            hidden_dims,
                            image_dim,
                            do_res,
                            grn,
                            drop_rate,
                            diagnose_dim)
            for _ in range(num_modalities)
        ])
        
        # 各模态图像特征融合
        self.modality_fusion = ModalityFusion(
            diagnose_dim=diagnose_dim,
            num_modalities=num_modalities,
            num_diagnoses=num_diagnoses
        )
        
        # self.classifier = nn.Sequential(
        #     nn.Linear(diagnose_dim, diagnose_dim // 2),
        #     # nn.Dropout(0.1),
        #     nn.ReLU(),
        #     nn.Linear(diagnose_dim // 2, 1),
        #     nn.Sigmoid()
        # )
        

    def forward(self, inputs, return_encoded_tokens=True):
        # !!! training=True when return_loss=True
        # images = inputs['images'].to(device)
        
        # 编码每个模态
        modality_features = []
        for i, encoder in enumerate(self.modality_encoders):
            features = encoder(inputs[:,i:i+1,...],False)
            modality_features.append(features)

        # 堆叠特征
        modality_features = torch.stack(
            modality_features, dim=2)  # [B, M, N, D]

        # 融合特征
        fused_features, modality_probs = self.modality_fusion(
            modality_features)

        if return_encoded_tokens:
            return fused_features
        else:
            return fused_features, modality_probs
        


if __name__=="__main__":
    import sys
    sys.path.append('/data/xintong/Projects/LargeModel/MR_CLIP/')
    from config.manager import ConfigManager
    config_manager = ConfigManager('/data/xintong/Projects/LargeModel/MR_CLIP/config/multi_modal_cfg.yaml')
    cfg = config_manager.get_config()['model']
    
    gpu_id=1
    network = ModalityEncoder(cfg['image']).cuda(gpu_id)
    with torch.no_grad():
        # print(network)
        x = torch.randn((2, 1, 32, 512, 512)).cuda(gpu_id)
        diagnosis_features, attention_maps=network(x)
        print(diagnosis_features.shape,attention_maps.shape)
    
    network = ModalityFusion(
        diagnose_dim=cfg['image']['diagnose_dim'],
        num_modalities=cfg['image']['num_modalities'],
        num_diagnoses=cfg['image']['num_diagnoses']
    ).cuda()
    
    with torch.no_grad():
        print(network)
        x = torch.stack([torch.randn((2, 10, 512)) for _ in range(5)],dim=2).cuda()
        diagnosis_features, modality_probs=network(x)
        print(diagnosis_features.shape, modality_probs.shape)
