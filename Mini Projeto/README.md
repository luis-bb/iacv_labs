# Mini Projeto · Veículos em rotundas

Esta pasta contém o necessário para executar as tarefas 1 a 3 noutro computador. O programa configura a cena, deteta veículos com YOLO11s-OBB e acompanha cada veículo com um identificador e um rasto. A contagem de veículos fica fora destas três tarefas.

## 1. Copiar a pasta

Transfere a pasta **Mini Projeto** inteira. Se recebeste o ZIP, extrai-o para uma pasta com permissões de escrita. Abre o terminal na pasta que contém `main.py` e `requirements.txt`.

| Caminho | Conteúdo |
| --- | --- |
| `main.py` e `roundabout/` | Programa e módulos Python |
| `configs/` | Uma configuração por rotunda, com as regiões, linhas e parâmetros |
| `data/videos/` | Os vídeos originais 000, 005 e 011 em MP4 |
| `models/` | Modelo original e seis variantes com ajuste parcial |
| `comparison/` | Resultados da comparação e identificação das amostras |
| `experiment/` e `annotations/` | Código opcional de treino e avaliação, com referências locais |
| `requirements.txt` | Dependências com versões fixas |

Os vídeos, os pesos e as configurações já estão incluídos. Só precisas de internet para obter o Python e instalar as dependências caso ainda não estejam disponíveis. Podes executar o projeto em CPU.

## 2. Instalar no Windows

Usa **Python 3.12 de 64 bits**. No PowerShell, executa estes comandos uma vez.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Se o comando `py` não existir, confirma a versão com `python --version` e usa `python -m venv .venv` na primeira linha se tiveres o Python 3.12. Os restantes comandos usam o interpretador do ambiente virtual diretamente.

## 3. Confirmar a instalação

Começa com 36 fotogramas de cada vídeo. Este ensaio guarda as saídas numa pasta separada.

```powershell
.\.venv\Scripts\python.exe main.py --device cpu --limit 36 --results ensaio
```

Abre `ensaio/video_005/tracking.mp4`. Deves ver as caixas orientadas, os identificadores e os rastos. No total, o ensaio gera dois MP4 por sequência. O primeiro arranque pode demorar enquanto o modelo é carregado.

## 4. Escolher o modelo e processar os três vídeos

O modelo original continua a ser a opção predefinida. Nos 33 fotogramas anotados das rotundas, deu menos falsos positivos e o melhor F1 de deteção. As opções ra e mix pertencem ao primeiro ensaio. As opções b, c, d e e pertencem ao treino alargado. Cada comando escreve numa pasta própria.

```powershell
# DOTA original, em results/
.\.venv\Scripts\python.exe main.py

# Ajuste com RAIVD, em results-ra/
.\.venv\Scripts\python.exe main.py --variant ra

# Ajuste com RAIVD e B3D, em results-mix/
.\.venv\Scripts\python.exe main.py --variant mix
```

Para testar rapidamente a variante mista num só vídeo, usa `.\.venv\Scripts\python.exe main.py --variant mix data/videos/video_005.mp4 --limit 60 --results ensaio-mix`. Se quiseres reutilizar as deteções, volta a indicar a mesma variante e a mesma pasta.

## Ensaio alargado A–E

A pasta autónoma inclui os sete modelos, os CSV do primeiro ensaio e os resultados novos em [comparison/wide/](comparison/wide/). Para repetir a comparação, consulta [o protocolo](experiment/README.md). As quatro opções novas usam as mesmas duas escalas no programa principal. Cada uma guarda as saídas numa pasta própria, por exemplo `results-e/`.

| Opção | Dados do ajuste | Imagens | F1 local | FP / falhas | mAP local 50–95 | HOTA externo |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A · `base` | DOTA original | — | **93,27%** | **10** / 18 | 57,92% | 37,55% |
| `b` | RAIVD | 900 | 91,84% | 20 / 15 | 57,24% | 37,71% |
| `c` | RAIVD + B3D | 2 100 | 92,31% | 19 / 14 | **58,59%** | 38,32% |
| `d` | Três conjuntos, sem filtro | 2 600 | 92,06% | 19 / 15 | 58,19% | **38,59%** |
| `e` | Três conjuntos, VisDrone filtrado | 2 600 | 91,88% | 21 / 14 | 58,44% | 38,12% |

O F1 usa o limiar 0,30 antes do seguimento, em 33 imagens com 212 veículos. A mAP considera vários limiares de IoU e a ordenação por confiança. O filtro recuperou um veículo no vídeo 005 e acrescentou dois falsos positivos no 000. No 011 os totais foram iguais. Para limitar deteções falsas, mantém-se `base` por predefinição. HOTA foi medido no VisDrone-MOT. As três sequências locais só têm verificações pontuais de identidade.

```powershell
.\.venv\Scripts\python.exe main.py --variant d data/videos/video_005.mp4
.\.venv\Scripts\python.exe main.py --variant e data/videos/video_005.mp4
```

### Treino no Google Colab

1. Abre [Google Colab](https://colab.research.google.com/) e carrega [Treino_Colab.ipynb](Treino_Colab.ipynb). Seleciona uma GPU se estiver disponível.
2. Para treinar a partir das características já extraídas, mantém `RAPIDO = True`. Executa a primeira célula e seleciona juntos **Mini Projeto.zip** e **Cache_Treino.zip**. Esta cache opcional é distribuída separadamente. Inclui os dados necessários ao ajuste e à escolha dos pesos. A avaliação usa os vídeos locais.
3. Para repetir tudo desde as imagens públicas, escolhe `RAPIDO = False` e envia apenas **Mini Projeto.zip**. Reserva 12 GB livres. Este modo repete a extração e acrescenta os testes externos de deteção e seguimento. Depende da disponibilidade dos servidores.
4. Executa as restantes células por ordem e guarda `Treino_ABCDE.zip` antes de fechar a sessão. Para usar os novos pesos, extrai a pasta `models/` para uma cópia do projeto e processa os vídeos sem `--reuse`. Os pesos voltam a ter os mesmos nomes.

O treino usa CUDA quando disponível. As medições entregues foram feitas em CPU. O notebook foi verificado localmente com os dados em cache. A sessão remota e a GPU do Colab ficaram por testar.

### Resultados do primeiro ajuste

| Medida | Original | RAIVD | RAIVD + B3D |
| --- | ---: | ---: | ---: |
| F1 de deteção nas rotundas da disciplina | **93,27%** | 92,06% | 92,02% |
| Falsos positivos nas 33 imagens | **10** | 19 | 18 |
| Veículos em falta nas 33 imagens | 18 | **15** | 16 |
| F1 de validação RAIVD | 67,65% | 70,27% | **70,89%** |
| F1 de validação B3D | 68,94% | 79,85% | **83,86%** |
| F1 em VisDrone-DET | 10,60% | 11,65% | **12,15%** |
| HOTA em VisDrone-MOT | 37,55% | 37,55% | **37,91%** |
| IDF1 em VisDrone-MOT | **35,66%** | 35,18% | 35,31% |
| MOTA em VisDrone-MOT | **18,39%** | 14,79% | 10,99% |

A deteção nesta tabela usa uma única passagem, antes dos filtros temporais. O seguimento medido no VisDrone usa 288 fotogramas de seis sequências. O F1 de 98,1% nos apontamentos originais refere-se às caixas finais de seguimento dos vídeos locais, uma medição diferente.

Consulta [os resultados em CSV](comparison/) e o [protocolo de treino e avaliação](experiment/README.md). O treino e a transferência dos datasets públicos são opcionais. Não precisas desses datasets para usar os modelos fornecidos.

O programa escolhe a GPU se o PyTorch instalado disponibilizar CUDA. Para usar sempre a CPU, acrescenta `--device cpu`. Cada execução substitui as saídas das sequências processadas na pasta de destino. Usa `--results outro_nome` para guardar uma experiência em separado.

### Comandos opcionais

```powershell
# Processar apenas o vídeo 005
.\.venv\Scripts\python.exe main.py data/videos/video_005.mp4

# Repetir os filtros e o seguimento após uma execução completa
.\.venv\Scripts\python.exe main.py --reuse

# Gerar imagens e dados sem codificar os vídeos
.\.venv\Scripts\python.exe main.py --no-video --results dados

# Consultar os restantes parâmetros
.\.venv\Scripts\python.exe main.py --help
```

Usa `--reuse` apenas se a pasta de resultados já contiver as deteções das sequências pedidas. Para recuperar o ensaio curto usa `--reuse --results ensaio`, sem `--limit`. Se mudares o vídeo, modelo ou escala, repete a execução sem `--reuse`.

## 5. Consultar os resultados

Por predefinição, as saídas ficam em `results/video_000/`, `results/video_005/` e `results/video_011/`, junto ao programa. A pasta `.ultralytics/` guarda as definições locais do detetor.

| Ficheiro | Como interpretar |
| --- | --- |
| `scene.jpg` | Região de interesse, ilha central e linhas de entrada e saída |
| `detections.mp4` | Deteções confirmadas. A marca FG indica um pesado identificado por segmentação do primeiro plano |
| `tracking.mp4` | ID e rasto por veículo. O símbolo ~ indica uma posição estimada |
| `tracks.csv` | ID, fotograma, tempo em segundos, caixa, classe, confiança e origem da posição |
| `trajectories.jpg` | Percursos completos sobre o primeiro fotograma |
| `summary.json` | Número de trajetórias, observações e posições estimadas |

Em `tracks.csv`, `observed` indica uma observação, `flow` uma estimativa por fluxo ótico e `interpolated` uma interpolação. Os IDs são locais a cada vídeo. O mesmo veículo pode originar vários fragmentos. Os ficheiros JSONL e a subpasta `auxiliary/` permitem reutilizar as deteções.

## Resultados para o relatório

Os resultados dos vídeos 000, 005 e 011 estão em [results](results/). Para o relatório, usar `journeys.csv` para os percursos, `gates.csv` para as contagens e médias de espera, e `vehicles.csv` para os tempos individuais. `trajectories.csv` contém as posições por fotograma. Cada pasta inclui imagens da cena, da deteção e do seguimento.

As [tabelas de avaliação](comparison/task6/) usam a linha SE revista do vídeo 005. A [configuração original e os respetivos resultados](comparison/task6/baseline/) permitem comparar as duas versões. O [protocolo e as limitações](TAREFA_6.md) descrevem a amostra e a correção. Os [apontamentos](Apontamentos_Tarefas_4-6.pdf) incluem figuras e tabelas.

A [reprodução animada](apontamentos/figuras/replay_tarefas_4-6.gif) mostra a entrada e a saída do pesado recuperado no vídeo 000 e um exemplo de espera junto à linha SE.

Com as dependências instaladas, é possível reproduzir a avaliação a partir dos CSV e das deteções filtradas incluídos no repositório, sem voltar a executar o detetor.

```bash
python -m experiment.evaluate --output results/reavaliacao
```

## Linux

Os comandos equivalentes para uma instalação com Python 3.12 são os seguintes. A validação desta cópia foi feita em Windows x64, em CPU.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python main.py --device cpu --limit 36 --results ensaio
.venv/bin/python main.py
```

## Outros vídeos

Cada configuração depende da geometria e da resolução da respetiva cena. Para outro vídeo, adapta uma cópia do JSON em `configs/` e passa-a com `--config` juntamente com o caminho de um único vídeo. Os caminhos indicados na linha de comandos são relativos ao diretório do terminal. Os caminhos predefinidos são relativos ao ficheiro `main.py`.
