# Treino e comparação · ensaio alargado A–E

A partir de `Mini Projeto`, usa o [notebook para o Colab](../Treino_Colab.ipynb) ou os comandos seguintes. Na pasta original, o notebook encontra-se em `Mini Projeto/`. Os comandos de treino substituem as cópias dos pesos B–E e os CSV de trabalho em `results/wide/`. Preserva os ficheiros fornecidos se pretenderes comparar execuções.

## Repetir localmente

Instala as dependências da raiz e de `experiment/requirements.txt`. Com o ambiente Python ativo, executa estes módulos na pasta de `main.py`.

```bash
python -m experiment.download --wide
python -m experiment.prepare
python -m experiment.wide ra b3d vis val
python -m experiment.wide_train
python -m experiment.predict --wide
python -m experiment.score --wide
python -m experiment.average_precision --wide
python -m experiment.sensitivity --wide
python -m experiment.clips --wide
```

Para usar as características já extraídas, descomprime o ficheiro opcional `Cache_Treino.zip` na raiz de uma cópia do projeto, omite as três primeiras linhas e acrescenta `--local` a cada comando com `--wide` que sobrar. O treino continua a partir do DOTA original. Neste modo os testes cobrem as rotundas locais. Para avaliar só os pesos fornecidos, omite também `wide_train`. Os pesos de referência estão em `models/`, os CSV medidos em `comparison/wide/`. Os dados externos só são necessários para repetir a extração e os testes públicos.

## Imagens e perspetiva

- **A** é o YOLO11s-OBB pré-treinado em DOTA. **B** usa as primeiras 900 imagens originais do RAIVD fora da rotunda 2, com 16 426 veículos de sete rotundas. **C** acrescenta 1 200 imagens sorteadas entre as 12 700 de treino B3D, com 20 113 veículos. A ordem do arquivo RAIVD e os fotogramas próximos limitam a diversidade. As imagens dos vídeos da disciplina ficaram fora do treino.
- **D e E** partilham a amostra de C. Cada variante acrescenta 500 imagens de VisDrone-DET de treino, com 14 493 veículos das classes 4, 5, 6 e 9. Ambas totalizam 2 600 imagens e 51 032 caixas. Mantiveram-se RAIVD e B3D fixos para estudar apenas a seleção do VisDrone. A inspeção de amostras desses dois conjuntos mostrou vistas predominantemente superiores.
- **E** usa a seleção de vistas de cima. Nas imagens com seis ou mais veículos, ordenaram-se os centros pela coordenada vertical. Calculou-se a razão das medianas da raiz da área das caixas, entre o terço inferior e o superior. As primeiras 900 imagens com razão entre 0,65 e 1,60 foram revistas em miniatura. Favoreceram-se coberturas visíveis, pouca fachada lateral, ausência de horizonte e pouca convergência da via. Das 580 aceites, sortearam-se 500. `experiment/viewpoints.csv` fixa as decisões visuais para permitir a reprodução. O CSV homónimo dos resultados inclui as razões de escala. Este critério é aproximado e não mede a inclinação da câmara.
- **D** usa o mesmo segmento do arquivo e mínimo de seis veículos, sem condição de perspetiva. Baralhou-se a lista de imagens e escolheu-se, sem reposição, a imagem com a contagem de veículos mais próxima de cada imagem de E. Os dois grupos partilham 76 imagens. Os prefixos dos nomes dos ficheiros são 96 em D e 29 em E. Também variam iluminação, escala e densidade espacial. Um só sorteio não permite atribuir as diferenças exclusivamente ao ângulo.
- As amostras vêm das fontes identificadas abaixo. `download --wide` lê o B3D completo e intervalos adicionais de RAIVD e [VisDrone-DET train](https://huggingface.co/datasets/myn0908/Visdrone2019DET). Verifica os blocos por SHA-256. A comparação exclui duplicados exatos entre treino e avaliação pública. Não exclui cenas visualmente próximas.

## Ajuste e seleção

Cada variante inicia nos pesos A. A semente é 427. Há uma reflexão horizontal determinística para cerca de metade das imagens de treino, com transformação das caixas. O lado maior é de 960 px no RAIVD e VisDrone e 640 px no B3D. A regra de IoU e a perda são as do primeiro ensaio, com até 160 propostas sorteadas por imagem. Excluem-se negativos centrados em zonas ignoradas do VisDrone. Guardam-se os vetores das propostas em FP16 e treina-se em FP32. Cinco imagens B3D, 15 do grupo D do VisDrone e nove do grupo E não tiveram propostas elegíveis. Ficaram no manifesto sem contribuírem para o gradiente.

O Adam dá peso igual à perda média de cada origem. Começa nas duas saídas de veículos por escala, com taxa 0,003. A partir do passo 9, ajusta também as três convoluções 1×1 imediatamente anteriores, com taxa 0,00015. As outras linhas da última camada ficam fixas, mas a representação de classificação é partilhada. O extrator, a normalização, as caixas e os ângulos ficam congelados. Trata-se de ajuste parcial. Os rótulos horizontais não supervisionam a rotação.

Selecionou-se a menor perda média nas mesmas validações RAIVD e B3D do ensaio inicial. A paragem antecipada exige pelo menos 16 passos e oito sem melhoria, com máximo de 40. B recuperou o passo 7. C, D e E usaram o 40. Comparar o primeiro ensaio com este também envolve mudanças no treino, além da quantidade de imagens.

## Interpretar os resultados

- `manifest.csv` inclui as imagens, hashes, veículos e propostas. `loss.csv` guarda a perda antes de cada atualização e a validação posterior. `detection.csv` e `tracking.csv` mantêm o protocolo abaixo. As previsões de cada modelo foram confrontadas com a inferência individual numa imagem de controlo.
- `ap.csv` usa as 33 imagens locais, uma classe, IoU rodada, propostas a partir de 0,001, atribuição por confiança e precisão interpolada em 101 níveis de cobertura. A mAP é a média das AP de 0,50 a 0,95 em passos de 0,05. O F1 usa confiança 0,30, IoU 0,50 e associação um a um.
- `sensitivity.csv` compara os seis limiares nas 33 imagens. `threshold_check.csv` escolhe o melhor F1 em 27 imagens e aplica esse limiar às outras seis. O modelo C a 0,50 chega a 93,63% no agregado. Nas seis imagens, C e A obtêm ambos 90,14% com os limiares escolhidos. A amostra é pequena e já foi observada em experiências anteriores. Este teste não altera o limiar do seguidor.
- `clips.csv` e os ficheiros por vídeo registam o ensaio local em três excertos. O teste externo tem 288 fotogramas do VisDrone-MOT. As medidas de identidade externas não correspondem a uma avaliação integral dos vídeos locais.

---

## Primeiro ensaio · ra e mix

Os três ficheiros de pesos deste ensaio estão em `models/`. A execução normal com `main.py` só precisa das dependências da raiz. A pasta `comparison/` contém os resultados medidos. **O treino é opcional.** Usa uma cópia do projeto se quiseres preservar os pesos fornecidos, pois `experiment.finetune` volta a escrever as variantes `ra` e `mix`.

### Procedimento em Windows

Abre o PowerShell na pasta de `main.py` e prepara o ambiente como indicado no README principal. Usa Python 3.12 de 64 bits. Para repetir os ensaios, reserva espaço para os dados externos e as imagens preparadas. O script obtém cerca de 0,95 GB pela rede. As fontes públicas podem mudar ou limitar o acesso.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r experiment/requirements.txt
& $python -m experiment.download
& $python -m experiment.prepare
& $python -m experiment.finetune
& $python -m experiment.predict
& $python -m experiment.score
& $python -m experiment.sensitivity
& $python -m experiment.clips
```

Em Linux, executa os mesmos módulos a partir da raiz com `.venv/bin/python -m`. Para avaliar os pesos fornecidos sem repetir o treino, omite apenas `experiment.finetune`. As novas medições ficam em `results/finetune/`.

## Origem e divisão dos dados

- [RAIVD, Puertas et al. (2022)](https://doi.org/10.3390/data7040047) · [Dados originais](https://zenodo.org/records/6407460). Primeiras 200 imagens do arquivo original, na ordem de armazenamento. As rotundas 1 e 3 fornecem 170 imagens e 2 169 veículos de treino. A rotunda 2 fornece 30 imagens e 41 veículos de validação. Incluem-se automóveis, autocarros e camiões.
- [B3D, Wu et al. (2022)](https://github.com/b3d-project/b3d) · 170 imagens distribuídas uniformemente pelas primeiras 2 000 entradas de treino, com 3 010 caixas. As primeiras 100 imagens da divisão de validação têm 4 430 caixas. São imagens de apenas três prefixos de ficheiros, com cenas semelhantes às de treino. Os resultados de validação podem ser otimistas.
- [VisDrone, Zhu et al.](https://github.com/VisDrone/VisDrone-Dataset) · Apenas avaliação externa, sem seleção de pesos. Usaram-se todas as 548 imagens DET de validação e os primeiros 48 fotogramas de seis sequências MOT de validação com veículos. Foram excluídos os 48 primeiros fotogramas da sequência 0086 por não terem anotações das categorias avaliadas. As cópias públicas de [DET](https://huggingface.co/datasets/myn0908/Visdrone2019DET) e [MOT](https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT) permitiram ultrapassar a indisponibilidade da ligação original.
- **Vídeos da disciplina** · 33 imagens, 212 caixas depois da região de interesse e das margens. As 27 imagens de desenvolvimento e as seis de verificação pertencem aos mesmos três vídeos. Não entraram na atualização dos pesos. As matrizes previamente estimadas estão em `experiment/reference/`. Em `annotations/` encontram-se as caixas e os pontos de controlo originais.

O descarregamento usa intervalos HTTP e valida cada bloco. Os ZIP parciais servem apenas para o leitor em `prepare.py`. A preparação verifica a ausência de imagens idênticas entre treino e avaliação. `manifest.csv` identifica os ficheiros usados e os respetivos SHA-256. A amostra de treino é limitada e a ordem física dos arquivos pode favorecer certas cenas.

## O que foi treinado

A partir de YOLO11s-OBB pré-treinado em DOTA, congelaram-se o extrator de características, a geometria, o ângulo e as classes sem interesse. Ajustaram-se os pesos e os termos independentes das saídas de veículos grandes e pequenos nas três convoluções finais de classificação, num total de 774 parâmetros elegíveis. O modelo `ra` usa apenas RAIVD para calcular gradientes. O modelo `mix` dá o mesmo peso às perdas dos dois conjuntos.

Os rótulos são horizontais. Para comparar as previsões com as anotações, projeta-se cada caixa orientada no seu retângulo horizontal envolvente. Entre as propostas com confiança superior a 0,002, são positivas as de IoU ≥ 0,50 e negativas as de IoU ≤ 0,25. As intermédias são omitidas. A perda usa entropia cruzada binária sobre o maior logit das duas classes, com alvo positivo igual à IoU limitada a [0,55, 0,93]. Uma penalização quadrática de 0,20 limita a alteração dos logits.

O treino usa a CPU, semente 427, Adam com taxa 0,003, 40 passos sobre todos os exemplos e características congeladas calculadas uma vez. RAIVD usa entrada de 960 px e B3D de 640 px. Em ambas as variantes escolheu-se o passo de menor perda média nas duas validações, entre 1 e 40. O melhor passo foi 8 em `ra` e 40 em `mix`. A curva está em `loss.csv`. Ambas as validações participaram nesta escolha.

## Protocolo de medição

- **Deteção** · Uma passagem por imagem, confiança ≥ 0,30, NMS de 0,50 e atribuição um a um com IoU ≥ 0,50. Nos vídeos locais usa-se IoU rodada. Nos conjuntos públicos usam-se as envolventes horizontais. A entrada é de 1024 px nos vídeos locais e no VisDrone. A comparação partilha os cálculos das camadas idênticas. O código verifica se os pesos congelados coincidem e se as saídas correspondem à inferência normal numa imagem de controlo.
- **VisDrone** · Classes 4, 5, 6 e 9 agrupadas (carro, carrinha, camião e autocarro). Excluem-se propostas sem correspondência com mais de metade da sua área em regiões ignoradas. Os resultados descrevem este protocolo específico para veículos. Não são valores oficiais do desafio.
- **Seguimento externo** · [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0 com HOTA, Identity e CLEAR. As sequências têm 288 fotogramas no total, com 120 identidades e 5 160 caixas. O seguidor usa uma escala, movimento local, associação, persistência e reunião de fragmentos. Usa 30 FPS como parâmetro comum das janelas temporais, sem as zonas ou filtros solares das rotundas locais.
- **Seguimento local** · Três excertos de 60 fotogramas com as duas escalas, estabilização e fundo do vídeo completo. O seguidor reinicia em cada excerto. Verificaram-se nove posições de três veículos e uma imagem anotada por excerto. Não se mediu uma nova pontuação global de seguimento nos 1 873 fotogramas.
- **Limiar** · `sensitivity.csv` compara seis limiares na deteção simples das 33 imagens. É uma análise exploratória. A opção `--high` do programa principal controla a associação e não reproduz por si só este teste.

## Leitura dos CSV

`detection.csv` usa `course` para o agregado dos vídeos da disciplina, `det` para VisDrone-DET e `ra_val` e `b3d_val` para as duas validações. `tracking.csv` apresenta métricas por sequência e uma linha `all` para cada modelo. As métricas estão na escala de 0 a 1, salvo contagens e a possibilidade de MOTA negativa. `clips.csv` guarda os IDs nos pontos de controlo. Cada variante atribui a sua própria numeração.
