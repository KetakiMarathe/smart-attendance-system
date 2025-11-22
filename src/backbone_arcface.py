import torch, torch.nn as nn, timm, math

class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)

    def forward(self, input, label):
        cosine = nn.functional.linear(
            nn.functional.normalize(input), nn.functional.normalize(self.weight)
        )
        sine = torch.sqrt(1.0 - torch.clamp(cosine**2, 0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        return ((one_hot * phi) + ((1.0 - one_hot) * cosine)) * self.s


class ArcFaceModel(nn.Module):
    def __init__(self, num_classes=None, emb_size=512, backbone_name="resnet50", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.embedding = nn.Linear(self.backbone.num_features, emb_size)
        self.arcface = ArcMarginProduct(emb_size, num_classes) if num_classes else None

    def forward(self, x, labels=None):
        feat = self.backbone(x)
        emb = nn.functional.normalize(self.embedding(feat), p=2, dim=1)
        if self.arcface and labels is not None:
            return self.arcface(emb, labels), emb
        return emb
