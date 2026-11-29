# Benchmark SCRFD vs RetinaFace e alinhamento

Abrir `Benchmark_SCRFD_vs_RetinaFace.ipynb` no Jupyter/VS Code e correr as células. A célula inicial corrige o diretório de trabalho. `LIMIT=0` avalia o conjunto WIDER Face Validation completo (3226 imagens); `SAVE_FIRST_IMAGES=10` guarda exemplos de detecção e face alignment só para as primeiras dez imagens.

Alternativa no PowerShell (dentro desta pasta):

```powershell
python scrfd_widerface.py --download --limit 0 --save-first-images 10 --output results/scrfd_wider_full
python retinaface_widerface.py --download --limit 0 --save-first-images 10 --output results/retinaface_wider_full
```

As pastas `results/` incluem métricas, CSV por imagem, curvas PR, gráficos, e exemplos de caixas/landmarks/crops alinhados. Foram removidos `detections.csv` de grandes dimensões (>85 MB em conjunto); uma nova execução regenera-os. `AP@0.5` é o AP da implementação do exercício, não a métrica oficial WIDER Easy/Medium/Hard. Os pesos SCRFD/RetinaFace são obtidos pelas bibliotecas (primeira execução pode requerer Internet).
