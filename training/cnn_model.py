
import torch
import torch.nn as nn


class SkinCancerCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(SkinCancerCNN, self).__init__()

        # Convolutional Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Convolutional Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Convolutional Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Convolutional Block 4
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.global_pool(x)

        x = self.classifier(x)

        return x


# ==========================================
# CNN MODEL TEST
# ==========================================

def create_cnn_model(num_classes=7):
    return SkinCancerCNN(num_classes=num_classes)


if __name__ == "__main__":

    device = torch.device("cpu")

    model = create_cnn_model(num_classes=7)
    model = model.to(device)

    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("CNN architecture created successfully!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Number of classes:", output.shape[1])
    print("Total parameters:", f"{total_parameters:,}")
    print("Device:", device)
