import torch
import torch.nn as nn
from models.basic_module import BasicModule
import os

# the path of pretrain_model of Alexnet
abs_dir = os.path.dirname(__file__)
# pretrained_model_path = os.path.join(abs_dir, "alexnet-owt-4df8aa71.pth")
pretrained_model_path = os.path.join(abs_dir, "pretrained/alexnet_mirflickr_64bit.pth")


class AlexNet(BasicModule):

    def __init__(self, bitlen, mode='hash'):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        # self.classifier = nn.Sequential(
        #     nn.Dropout(),
        #     nn.Linear(256 * 6 * 6, 4096),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(),
        #     nn.Linear(4096, 4096),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(4096, bitlen),
        # )
        # 共享的特征层
        self.shared_layers = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
        )
        self.mode = mode
        # 根据模式选择不同的输出层
        if mode == 'hash':
            self.final_layer = nn.Linear(4096, bitlen)
        elif mode == 'classify':
            self.final_layer = nn.Linear(4096, 24)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        # x = self.classifier(x)
        # x = torch.tanh(x)
        x = self.shared_layers(x)
        x = self.final_layer(x)

        if self.mode == 'hash':
            x = torch.tanh(x)
        # else:
            # x = torch.sigmoid(x)
        return x


def alexnet(bitlen, pretrained=True, mode='hash'):
    model = AlexNet(bitlen, mode)
    if pretrained:
        model.init_pretrained_weights(pretrained_model_path)
    return model
