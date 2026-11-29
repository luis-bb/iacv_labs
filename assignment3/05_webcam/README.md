# Aplicação de webcam integrada

Executa SCRFD + ArcFace (InsightFace buffalo_l), DINOv2 fine-tuned (expressões), ResNet18 multitask (idade/género) e comparação com galeria consentida. Interface lateral apresenta Top-3 expressões e percentagens; previsão refresca de ~0.5 s em 0.5 s por defeito, deteção continua em todos os frames. Não há rastreamento de identidades entre frames.

Na pasta `05_webcam`, com o ambiente Windows **cvc-a2** já preparado:

```powershell
python check_environment.py
python face_analysis_webcam.py --source 0 --width 640 --height 480 --detector-device cuda --device auto --top-k 3 --prediction-interval 0.5 --identity-threshold 0.5 --gallery-dir "..\galeria_privada\embeddings" --stats-csv resultados/performance_nova.csv
```

O ONNX Runtime GPU recomendado para o ambiente CUDA 12.6 é `onnxruntime-gpu==1.20.2`; o pacote GPU mais recente que utilizaste exigia CUDA 13 e falhou. Não reinstales PyTorch desnecessariamente. A opção de identificação carrega o ArcFace no mesmo FaceAnalysis do SCRFD. Sem galeria, a identidade será `Unknown`.

Teclas: Q/Esc sair, P pausar, E expressões, A idade, G género, I identidade, R reler galeria, K landmarks, H ajuda, B/N navegar por cartões. `--help` mostra as restantes opções.

*Não guardar vídeos ou rostos sem consentimento.* Este script regista apenas tempos de processamento e número de rostos em CSV quando solicitado.
