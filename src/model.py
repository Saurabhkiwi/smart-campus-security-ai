import torch
import torch.nn as nn
from torchvision import models


class CNNFeatureExtractor(nn.Module):
    """
    Uses a pretrained ResNet-18 to extract a 512-D feature vector from each frame.
    """

    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # remove the last fully connected layer -> get features instead of class scores
        self.feature_extractor = nn.Sequential(*list(base.children())[:-1])  # up to avgpool

    def forward(self, x):
        """
        x: (B, 3, H, W)
        returns: (B, 512)
        """
        feat = self.feature_extractor(x)      # (B, 512, 1, 1)
        feat = feat.view(feat.size(0), -1)    # (B, 512)
        return feat


class CNN_LSTM_Anomaly(nn.Module):
    """
    CNN + LSTM model for sequence-level anomaly detection.

    Input:  (B, T, 3, H, W)
    Output: logits (B, 1)  -- use with BCEWithLogitsLoss
    """

    def __init__(self, feature_dim=512, hidden_dim=256, num_layers=1, bidirectional=False):
        super().__init__()
        self.cnn = CNNFeatureExtractor()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(lstm_out_dim, 1)  # binary classification

    def forward(self, frames):
        """
        frames: (B, T, 3, H, W)
        """
        B, T, C, H, W = frames.shape
        # merge batch and time to pass through CNN
        frames = frames.view(B * T, C, H, W)     # (B*T, C, H, W)
        feats = self.cnn(frames)                 # (B*T, 512)
        feats = feats.view(B, T, -1)             # (B, T, 512)

        lstm_out, _ = self.lstm(feats)           # (B, T, hidden_dim or 2*hidden_dim)
        last_hidden = lstm_out[:, -1, :]         # (B, hidden_dim or 2*hidden_dim)

        logits = self.fc(last_hidden)            # (B, 1)
        return logits
