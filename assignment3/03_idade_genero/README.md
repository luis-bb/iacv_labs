# Idade e género aparente — ResNet18 multitask (UTKFace)

- Treinar: `train_save.py` (usa `models_cnn.py` e `utkloader.py`)
- Avaliar: `evaluatev2.py` (precision/recall/F1 género; MAE idade e demais métricas do código)
- Checkpoint partilhado com a aplicação: `../05_webcam/checkpoints/resnet18_lr3e4.pt`. Mantém dados de treino no checkpoint; os pesos coincidem com os da versão anteriormente integrada.

Exemplo PowerShell, nesta pasta:

```powershell
python train_save.py --data-dir "C:\datasets\UTKFace" --epochs 10 --lr 0.0003 --model-name nova_experiencia
python evaluatev2.py --checkpoint "..\05_webcam\checkpoints\resnet18_lr3e4.pt" --data-dir "C:\datasets\UTKFace"
```

O dataset UTKFace não é distribuído. O modelo estima idade aparente e rótulos male/female como definidos nas anotações UTKFace; não infere a identidade de género.
