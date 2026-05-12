import torch
import torch.nn as nn


NUM_CLASSES = 8


class AudioCNN(nn.Module):
    # 3-block CNN for mel spectrogram classification
    # outputs 128-dim feature vector for fusion
    
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        
        # conv blocks: 1->32->64->128 filters
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # handles any input size which is nice
        )
        
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),  # without this it overfits hard
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        
        self.classifier = nn.Linear(128, n_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = self.bottleneck(x)
        return self.classifier(x)
    
    def extract_features(self, x):
        # get the 128-d vector before classifier (for fusion)
        x = self.features(x)
        return self.bottleneck(x)


class TextRNN(nn.Module):
    # BiLSTM for text emotion classification
    # embedding -> bilstm -> concat last hidden -> FC
    
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128,
                 n_layers=2, n_classes=NUM_CLASSES):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=n_layers, batch_first=True,
            bidirectional=True, dropout=0.3  # reads both directions
        )
        
        # bilstm gives 2*hidden_dim
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(128, n_classes)
    
    def forward(self, x):
        emb = self.embedding(x)
        _, (hidden, _) = self.lstm(emb)
        
        # concat forward + backward hidden
        fwd = hidden[-2]
        bwd = hidden[-1]
        combined = torch.cat([fwd, bwd], dim=1)
        
        feats = self.bottleneck(combined)
        return self.classifier(feats)
    
    def extract_features(self, x):
        emb = self.embedding(x)
        _, (hidden, _) = self.lstm(emb)
        fwd = hidden[-2]
        bwd = hidden[-1]
        combined = torch.cat([fwd, bwd], dim=1)
        return self.bottleneck(combined)


class EarlyFusionNet(nn.Module):
    # concat audio + text features then classify
    def __init__(self, audio_dim=128, text_dim=128, n_classes=NUM_CLASSES):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(audio_dim + text_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, audio_feats, text_feats):
        combined = torch.cat([audio_feats, text_feats], dim=1)
        return self.classifier(combined)
