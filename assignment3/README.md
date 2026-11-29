# WIDER Face Validation — avaliação completa, apenas 10 imagens guardadas

Notebook: `Benchmark_SCRFD_vs_RetinaFace.ipynb`

## Configuração incluída

```python
LIMIT = 0                # processa todas as 3226 imagens na avaliação
SAVE_FIRST_IMAGES = 10   # guarda imagens desenhadas/crops/TXT só para as 10 primeiras
RUN_MODELS = True
```

Executa o notebook a partir da pasta que contém os scripts Python. Os dois detetores usam as mesmas imagens e parâmetros.

## O que é guardado?

- **Todas as 3226 imagens contribuem** para `metrics.json`, `per_image.csv`, `detections.csv`, `robustness.csv`, `pr_curve.csv` e os gráficos/tabelas de benchmark.
- **Apenas as primeiras 10 imagens** são guardadas na pasta `visualizations/` (caixas e landmarks).
- Em `aligned_faces/`, são guardados todos os rostos alinhados **dessas 10 imagens**, pelo que pode haver mais de 10 ficheiros JPG.
- Em `wider_predictions/`, são guardadas previsões TXT apenas para as primeiras 10 imagens. Para exportar previsões em formato WIDER para um scorer externo sobre as 3226 imagens, corre sem `--save-first-images`.
- Uma nova execução na mesma pasta de resultados substitui os ficheiros gerados anteriormente.

## Executar por terminal

```powershell
python scrfd_widerface.py --download --limit 0 --save-first-images 10 --output results/scrfd_wider_full
python retinaface_widerface.py --download --limit 0 --save-first-images 10 --output results/retinaface_wider_full
```

## Verificação do limite de escrita

```bash
python test_artifact_limit.py
```

O teste cria 3 imagens sintéticas, avalia todas e verifica que apenas as primeiras 2 geram previews, crops e TXT. Não testa o desempenho real dos modelos.

**Notas:** A AP calculada pelo código é personalizada, não a AP oficial Easy/Medium/Hard. A avaliação completa de ambos os modelos pode demorar bastante, em especial RetinaFace em CPU.
