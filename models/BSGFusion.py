import torch
import torch.nn as nn
from base_blocks.FE import FeatureExtraction
from base_blocks.MSPG import MSPG
from base_blocks.SGCA import SGCA
from base_blocks.FR import FeatureReconstruction
from base_blocks.IAFM import IAFM
from timm.models.layers import trunc_normal_


class BSGFusion(nn.Module):
    def __init__(self, in_cha=1, mid_cha=48, out_cha=1,
                 use_inverse=True, use_mspg=True, use_source_kv=True):
        super(BSGFusion, self).__init__()

        self.use_inverse = use_inverse
        self.use_mspg = use_mspg
        self.use_source_kv = use_source_kv

        self.ir_fe = FeatureExtraction(in_cha, mid_cha)
        self.vi_fe = FeatureExtraction(in_cha, mid_cha)

        def make_q_module():
            return MSPG(mid_cha) if self.use_mspg else nn.Conv2d(1, mid_cha, 1, bias=False)

        # 严格保证正向的 mspg1 和 mspg4 一定会生成
        self.mspg1 = make_q_module()  # IR 正向
        self.mspg4 = make_q_module()  # VI 正向
        
        # 反向的 mspg2 和 mspg3
        if self.use_inverse:
            self.mspg2 = make_q_module()  # IR 反向
            self.mspg3 = make_q_module()  # VI 反向

        # ---------- 融合先验模块：SGCA ----------
        # 严格保证正向的 sgca1 和 sgca4 一定会生成
        self.sgca1 = SGCA(mid_cha, mid_cha, use_source_kv=self.use_source_kv) # IR 正向
        self.sgca4 = SGCA(mid_cha, mid_cha, use_source_kv=self.use_source_kv) # VI 正向
        
        # 反向的 sgca2 和 sgca3
        if self.use_inverse:
            self.sgca2 = SGCA(mid_cha, mid_cha, use_source_kv=self.use_source_kv) # IR 反向
            self.sgca3 = SGCA(mid_cha, mid_cha, use_source_kv=self.use_source_kv) # VI 反向

        # ---------- 特征重建 ----------
        # 根据是否有反向图，计算 FR 模块的输入通道数（192 或 96）
        fr_in_cha = mid_cha * 4 if self.use_inverse else mid_cha * 2
        self.fr = FeatureReconstruction(fr_in_cha, out_cha, mid_cha=mid_cha)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, ir, vi):
        F_ir = self.ir_fe(ir)
        F_vi = self.vi_fe(vi)

        Q_ir1 = self.mspg1(ir)
        Q_vi1 = self.mspg4(vi)

        if self.use_source_kv:
            F_sgca1 = self.sgca1(F_ir, Q_ir1, Q_vi1)
            F_sgca4 = self.sgca4(F_vi, Q_vi1, Q_ir1)
        else:
            F_sgca1 = self.sgca1(F_ir, Q_ir1)
            F_sgca4 = self.sgca4(F_vi, Q_vi1)

        # 反向
        if self.use_inverse:
            ir_2 = 1 - ir
            vi_2 = 1 - vi
            Q_ir2 = self.mspg2(ir_2)
            Q_vi2 = self.mspg3(vi_2)

            if self.use_source_kv:
                F_sgca2 = self.sgca2(F_ir, Q_ir2, Q_vi2)
                F_sgca3 = self.sgca3(F_vi, Q_vi2, Q_ir2)
            else:
                F_sgca2 = self.sgca2(F_ir, Q_ir2)
                F_sgca3 = self.sgca3(F_vi, Q_vi2)

            F_fused = torch.cat([F_sgca1, F_sgca2, F_sgca3, F_sgca4], dim=1)
        else:
            F_fused = torch.cat([F_sgca1, F_sgca4], dim=1)

        Fused_image = self.fr(F_fused)
        out = Fused_image
        return out