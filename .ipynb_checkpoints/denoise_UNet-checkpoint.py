#!/usr/bin/env python
# coding: utf-8

# In[3]:


import torch
import torch.nn as nn

class AudioAutoencoder1D(nn.Module):
    def __init__(self, input_length=8192):
        super(AudioAutoencoder1D, self).__init__()
        
        # 编码器
        self.enc1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        self.enc3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        self.enc4 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        
        # 跳跃连接的1x1卷积（调整通道数）
        self.skip_conv1 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        self.skip_conv2 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        self.skip_conv3 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )
        
        # 解码器
        self.dec1 = nn.Sequential(
            nn.ConvTranspose1d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        self.dec2 = nn.Sequential(
            nn.ConvTranspose1d(512, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        self.dec3 = nn.Sequential(
            nn.ConvTranspose1d(256, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )
        
        # 最后一层不使用BatchNorm，保持原始输出范围
        self.dec4 = nn.Sequential(
            nn.ConvTranspose1d(128, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Tanh()  # 将输出限制在[-1, 1]范围内
        )
        
        # 验证网络形状
        self._check_network(input_length)
    
    def _check_network(self, input_length):
        """验证网络的输入输出形状是否匹配"""
        with torch.no_grad():
            dummy_input = torch.randn(1, 1, input_length)
            output = self.forward(dummy_input)
            print(f"输入形状: {dummy_input.shape}")
            print(f"输出形状: {output.shape}")
            assert output.shape == dummy_input.shape, f"形状不匹配: {output.shape} vs {dummy_input.shape}"
            print("网络形状验证通过！")
    
    def encode(self, x):
        """编码器前向传播"""
        # 编码路径，保存跳跃连接需要的特征
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        print(f"编码特征形状:")
        print(f"e1: {e1.shape}, e2: {e2.shape}, e3: {e3.shape}, e4: {e4.shape}")
        
        return e4, [e1, e2, e3]
    
    def decode(self, encoded, skip_features):
        """解码器前向传播"""
        e1, e2, e3 = skip_features
        
        # 解码路径，使用跳跃连接
        d1 = self.dec1(encoded)
        
        # 跳跃连接：拼接编码器的特征
        skip1 = self.skip_conv1(e3)
        d1_concat = torch.cat([d1, skip1], dim=1)  # 拼接到通道维度
        d2 = self.dec2(d1_concat)
        
        skip2 = self.skip_conv2(e2)
        d2_concat = torch.cat([d2, skip2], dim=1)
        d3 = self.dec3(d2_concat)
        
        skip3 = self.skip_conv3(e1)
        d3_concat = torch.cat([d3, skip3], dim=1)
        output = self.dec4(d3_concat)
        
        print(f"解码特征形状:")
        print(f"d1: {d1.shape}, d2: {d2.shape}, d3: {d3.shape}, output: {output.shape}")
        
        return output
    
    def forward(self, x):
        """完整的前向传播"""
        encoded, skip_features = self.encode(x)
        decoded = self.decode(encoded, skip_features)
        return decoded

# 使用示例
if __name__ == "__main__":
    # 创建模型
    model = AudioAutoencoder1D(input_length=8192)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型总参数数量: {total_params:,}")
    
    # 测试前向传播
    print("测试前向传播:")
    batch_size = 4
    input_audio = torch.randn(batch_size, 1, 8192)
    
    # 设置为训练模式以启用BatchNorm
    model.train()
    output = model(input_audio)
    
    print(f"批处理输入形状: {input_audio.shape}")
    print(f"批处理输出形状: {output.shape}")
    
    # 计算重建损失
    mse_loss = nn.MSELoss()
    loss = mse_loss(output, input_audio)
    print(f"重建损失 (MSE): {loss.item():.6f}")

