# Expressões faciais — treino, teste e inferência

- **Treino/fine-tuning:** `DINOv2_FineTune_Kaggle.ipynb` (executar no Kaggle com os inputs AffectNet Aligned e BTFER7). Contém uma célula `%%writefile` que gera `fer_finetune_kaggle.py`. O script independente também foi extraído aqui.
- **Avaliação:** o treino usa AffectNet `train`, validação interna para escolher o melhor checkpoint e avalia a partição `val` e o BTFER7 separadamente. Métricas e confusion matrices já obtidas estão em `resultados/`.
- **Teste local de imagem:** `DINOv2_FineTune_Inferencia_Local.ipynb` carrega o único checkpoint em `../05_webcam/models/finetuned_fer`. Para testar, coloca um recorte `face_crop.jpg` na pasta do notebook.

Modelo: DINOv2-small com fine-tuning das últimas camadas + cabeça neural. A organização numérica da cópia AffectNetCustom foi interpretada como FER2013; confirmar a documentação/labels para a análise final. `official_validation_verified` deve ser tratado com cautela: a pasta `val` da cópia Kaggle não prova ser a divisão oficial.

Os datasets não estão incluídos. Não é necessário o ZIP anterior dos embeddings fixos para utilizar o fine-tuned.
