# CVC Assignment 3 — projeto organizado (29/11/2026)

Organização seletiva do arquivo enviado. Mantém benchmark WIDER Face, fine-tuning DINOv2 de expressões, treino/avaliação ResNet18 UTKFace, identificação ArcFace e aplicação de webcam SCRFD + todos os classificadores. **Os checkpoints foram mantidos uma única vez para a aplicação; datasets e caches não são incluídos.**

## Estrutura

```text
CVC_Assignment3_Organizado/
├── 01_benchmark_detecao/     Notebook + SCRFD/RetinaFace + wider_eval + resultados (3226 imagens)
├── 02_expressoes/            Fine-tuning Kaggle, inferência e resultados AffectNet/BTFER7
├── 03_idade_genero/          Treino/teste ResNet18 (UTKFace), métricas do modelo
├── 04_identificacao/         Inscrição de voluntários, matching ArcFace e testes
├── 05_webcam/                Aplicação em tempo real + pesos DINOv2/ResNet18
├── galeria_privada/          Diretório vazio; restaurar templates do ZIP privado
├── requirements_*.txt
└── .gitignore
```

## Executar webcam imediatamente (Windows, ambiente cvc-a2)

```powershell
cd 05_webcam
python check_environment.py
python face_analysis_webcam.py --source 0 --width 640 --height 480 --detector-device cuda --device auto --top-k 3 --prediction-interval 0.5 --identity-threshold 0.5 --gallery-dir "..\galeria_privada\embeddings"
```

Os pesos DINOv2 e ResNet18 necessários à webcam já estão incluídos em `05_webcam/models/finetuned_fer` e `05_webcam/checkpoints/resnet18_lr3e4.pt`. O pacote InsightFace `buffalo_l` é obtido a partir da instalação local do InsightFace (tipicamente `~/.insightface/models/buffalo_l`), não está redistribuído aqui.

Para ver outras opções: `python face_analysis_webcam.py --help`. Se ainda não tiveres modelos, `python -m pip install -r ../requirements_runtime.txt` instala bibliotecas do runtime mas o InsightFace existente deve ser preservado. O TensorFlow/RetinaFace de benchmark pode ficar no ambiente já criado para a cadeira.

**Restaurar galeria original:** extrai o ZIP adicional `CVC_Assignment3_Galeria_Privada.zip` ao lado da pasta principal. Os 13 templates (dados biométricos privados) vão para `galeria_privada/embeddings/`. Se não restaurar, a webcam arranca mas mostra `Unknown` para os rostos.

## Benchmark de deteção e alinhamento

```powershell
cd 01_benchmark_detecao
python test_artifact_limit.py
```

Abre `Benchmark_SCRFD_vs_RetinaFace.ipynb`: `LIMIT=0` para as 3226 imagens e `SAVE_FIRST_IMAGES=10` para guardar apenas os exemplos visuais iniciais. As métricas e os gráficos existentes foram mantidos. Os CSV de deteções brutas (>85 MB) não são necessários para ler as métricas já calculadas e foram retirados; são regenerados quando o benchmark corre outra vez.

## Expressões (DINOv2)

Abre `02_expressoes/DINOv2_FineTune_Kaggle.ipynb` no Kaggle (AffectNet Aligned e BTFER7 anexados). O notebook inclui `%%writefile fer_finetune_kaggle.py`; o `.py` está disponível independentemente. Para testar o modelo sem treinar, abre `DINOv2_FineTune_Inferencia_Local.ipynb`, que carrega o checkpoint de `05_webcam`.

## Idade e género (ResNet18 multitask)

Dentro de `03_idade_genero`, executa `train_save.py --help` ou `evaluatev2.py --help`. Necessita de uma cópia local de UTKFace para treinar/avaliar. Checkpoint de referência único em `05_webcam/checkpoints/resnet18_lr3e4.pt`. Não é um classificador DINOv2.

## Identificação (ArcFace)

O modelo de identificação é ArcFace/buffalo_l, não DINOv2. Em `04_identificacao` estão os scripts de extração, inscrição e testes; em `05_webcam/gallery_cli.py` podes adicionar/eliminar/recarregar identidades. O limiar 0.5 é ilustrativo, não calibrado nem garantia de identificação. Identidades só podem ser inscritas com consentimento, e a galeria não deve ser partilhada.

## Removido do pacote principal

`kaggle.json` (credenciais), embeddings biométricos privados (ZIP separado), `__pycache__`, duplicados de pesos DINOv2/ResNet18, modelo UTKFace antigo `utk_resnet18.pt`, `fer_features` antigos, CSV de deteções brutas, scripts de depuração redundantes e medições repetidas. O original foi preservado; não foi alterado.

## Nota sobre a avaliação

Métricas WIDER são personalizadas e não equivalem à avaliação oficial Easy/Medium/Hard. As validações AffectNet exigem confirmar origem da divisão oficial e mapeamento de etiquetas. Idade/género são estimativas de aparência definidas pelo dataset; expressões não medem estados emocionais internos. Não colocar vídeos/rostos/dados biométricos em GitHub.
