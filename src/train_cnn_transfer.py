"""Optional CNN transfer-learning baseline using torchvision ResNet50.
Dataset folder format: data/cnn_train/<class_name>/*.jpg (ImageFolder).
"""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='data/cnn_train'); p.add_argument('--epochs',type=int,default=3); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--out',default='models/resnet50-fashion.pt'); a=p.parse_args()
 tf=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 ds=datasets.ImageFolder(a.data,transform=tf); dl=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=2)
 model=models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
 for param in model.parameters(): param.requires_grad=False
 model.fc=nn.Linear(model.fc.in_features,len(ds.classes)); opt=torch.optim.Adam(model.fc.parameters(),lr=1e-3); loss_fn=nn.CrossEntropyLoss()
 model.train()
 for epoch in range(a.epochs):
  total=correct=loss_sum=0
  for x,y in dl:
   opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
   loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
  print(f'Epoch {epoch+1}/{a.epochs}: loss={loss_sum/total:.4f} train_acc={correct/total:.4f}')
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); torch.save({'state_dict':model.state_dict(),'classes':ds.classes},a.out); print('Saved',a.out)
if __name__=='__main__': main()
