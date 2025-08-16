import torch,pdb
import torchvision
import torch.nn.modules
import torch.nn.functional as F
class FeatureAggregator(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FeatureAggregator, self).__init__()
        self.conv = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = torch.nn.BatchNorm2d(out_channels)
        self.relu = torch.nn.ReLU(inplace=True)
    
    def forward(self, *inputs):
        x = torch.cat(inputs, dim=1)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x
class resnet(torch.nn.Module):
    def __init__(self,layers,pretrained = False):
        super(resnet,self).__init__()
        if layers == '18':
            model = torchvision.models.resnet18(pretrained=pretrained)
        elif layers == '34':
            model = torchvision.models.resnet34(pretrained=pretrained)
        elif layers == '50':
            model = torchvision.models.resnet50(pretrained=pretrained)
        elif layers == '101':
            model = torchvision.models.resnet101(pretrained=pretrained)
        elif layers == '152':
            model = torchvision.models.resnet152(pretrained=pretrained)
        elif layers == '50next':
            model = torchvision.models.resnext50_32x4d(pretrained=pretrained)
        elif layers == '101next':
            model = torchvision.models.resnext101_32x8d(pretrained=pretrained)
        elif layers == '50wide':
            model = torchvision.models.wide_resnet50_2(pretrained=pretrained)
        elif layers == '101wide':
            model = torchvision.models.wide_resnet101_2(pretrained=pretrained)
        else:
            raise NotImplementedError
        
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.aggregator_1 = FeatureAggregator(in_channels=192,out_channels=128) 
        self.aggregator_2 = FeatureAggregator(in_channels=384,out_channels=256)  
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self,x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x1 = self.layer1(x) 
        x2 = self.layer2(x1) 
        x1_pool = self.pool(x1) 
        x2_agg = self.aggregator_1(x1_pool, x2)
        x2=x2+x2_agg  
        x3 = self.layer3(x2)
        x2_agg_pool = self.pool(x2_agg)
    
        x3_agg = self.aggregator_2(x2_agg_pool, x3)
        x3=x3+x3_agg
        x4 = self.layer4(x3)
        return x2,x3,x4
