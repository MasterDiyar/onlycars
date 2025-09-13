import torch
import torch.nn as nn
import torchvision.models as models


class CarConditionClassifier(nn.Module):
    def __init__(self, num_classes_cleanliness=1, num_classes_damage=1):
        super(CarConditionClassifier, self).__init__()

        # 1. Загружаем предобученную модель (основа)
        self.backbone = models.efficientnet_b0(weights='EfficientNet_B0_Weights.DEFAULT')

        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        # 2. "Голова" для определения чистоты
        self.cleanliness_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes_cleanliness)
        )

        # 3. "Голова" для определения повреждений
        self.damage_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes_damage)
        )

    def forward(self, x):
        features = self.backbone(x)
        cleanliness_output = self.cleanliness_head(features)
        damage_output = self.damage_head(features)

        return torch.sigmoid(cleanliness_output), torch.sigmoid(damage_output)