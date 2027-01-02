# Tarefa 6 — Avaliação do sistema

A configuração inicial acertou nas 31 entradas e em 22 das 27 saídas revistas. As cinco omissões ocorreram no acesso SE do vídeo 005. Alterou-se apenas o extremo da linha de saída, de (772, 697) para (763, 704), e repetiu-se a análise sobre as mesmas trajetórias. A configuração revista recuperou as cinco saídas. Esta comparação mede o efeito da correção na amostra usada para diagnosticar o problema.

## Amostra e protocolo

A avaliação usa a execução completa dos vídeos 000, 005 e 011 com o modelo base, duas escalas e os filtros temporais das tarefas 1–3. Para as estatísticas de tráfego, foram inspecionadas sequências de fotogramas originais com as linhas da cena sobrepostas, sem caixas do detetor. A revisão foi feita pelo assistente com acesso aos resultados anteriores. É uma verificação visual exploratória. Não houve um segundo anotador nem um teste cego.

| Vídeo | Cobertura das contagens | Motivo da escolha |
|---|---|---|
| 000 | Entrada SO nos fotogramas 0–134 e 640–845. Saída SE em 90–190 e 640–845. | Movimento da câmara, veículos pesados e filas |
| 005 | Quatro acessos, fotogramas 0–518 | Veículos lado a lado, espera e saídas perto da margem |
| 011 | Três acessos, fotogramas 0–448 | Menos tráfego e veículos estacionados junto à estrada |

Os intervalos incluem os dois extremos. Usaram-se vistas gerais com passos de 15 a 20 fotogramas, recortes dos acessos e passos menores perto das passagens. No 000, a transformação inversa de cada fotograma coloca as linhas sobre a imagem original. A referência conta a passagem do centro pela faixa da estrada, mesmo quando a linha virtual não cobre toda a largura útil. Não se conta um veículo que já passou a linha antes do início da sequência.

A [referência de tráfego](annotations/traffic.csv) contém 41 veículos e 58 movimentos. A descrição, o sentido e a posição no vídeo permitem associar cada observação ao ID desta execução. Os instantes são estimativas visuais em fotogramas, a partir de zero. Um campo vazio significa que o evento não foi avaliado ou não era observável. No 000, a ausência de um acesso na referência pode indicar uma passagem fora do intervalo escolhido. O programa não penaliza essas passagens.

## Deteção e seguimento

Nas 33 imagens dos ficheiros [vehicles](annotations/vehicles.csv), [additional](annotations/additional.csv) e [check](annotations/check.csv), aplicaram-se as margens da configuração, a região de interesse e a exclusão da ilha. Cada caixa de referência pode corresponder a uma única deteção confirmada de `filtered.jsonl`, com IoU orientada de pelo menos 0,50. Este resultado inclui filtragem temporal. As posições interpoladas e estimadas por fluxo ótico ficam fora da avaliação da deteção.

| Vídeo | Acertos | Falsos positivos | Falhas | F1 |
|---|---:|---:|---:|---:|
| 000 | 88 | 2 | 5 | 96,17% |
| 005 | 91 | 0 | 2 | 98,91% |
| 011 | 26 | 0 | 0 | 100,00% |
| Total | 205 | 2 | 7 | 97,85% |

A precisão foi 205/207 = 99,03% e a revocação foi 205/212 = 96,70%. O F1 é a média harmónica destas duas medidas. Ver [resultados por vídeo](comparison/task6/detection.csv).

Na primeira revisão de seguimento, procurou-se o centro mais próximo nas 27 posições de [controlo](annotations/continuity.csv), respeitando o raio de cada anotação. Os 27 pontos tiveram correspondência e os seis percursos conservaram o mesmo ID nos pontos observados. Uma troca de identidade entre dois pontos pode passar despercebida. A [revisão adicional](annotations/continuity_review.csv) marcou 24 centros em quatro sequências curtas do vídeo 000, incluindo o pesado parado e veículos próximos da entrada NE. As posições foram lidas em fotogramas estabilizados e convertidas para as coordenadas da imagem original. Os raios de associação são de 18 px nos carros e 30 px no pesado. No total, houve **47/51 correspondências** e **9/10 casos** mantiveram o mesmo ID em todos os pontos anotados. Das 47 correspondências, 42 vieram de observações e cinco de posições estimadas. As quatro falhas ocorreram no pesado parado, quando o centro da caixa saltou para a frente. Ver o [resumo por caso](comparison/task6/continuity_summary.csv). Estes pontos não cobrem todos os fotogramas e não permitem estimar HOTA ou IDF1 na rotunda. Na [avaliação externa anterior](comparison/wide/tracking.csv), o modelo base obteve HOTA de 37,55% e IDF1 de 35,66% em VisDrone-MOT, um cenário diferente.

## Contagens e atribuição de acessos

O erro absoluto médio (MAE) é a soma das diferenças absolutas entre estimativa e referência dividida pelo número de comparações. Para cada combinação de vídeo, acesso e sentido, contam-se IDs distintos. No 000, os dois intervalos do mesmo acesso são agrupados. Nos outros vídeos comparam-se diretamente os totais da tarefa 5.

| Indicador | Linha original | Linha revista |
|---|---:|---:|
| Contagem da saída SE no vídeo 005 (referência de 8) | 3 | 8 |
| Contagens exatas, incluindo acessos sem tráfego | 15/16 | 16/16 |
| MAE das contagens | 0,3125 veículos | 0 veículos |
| Entrada correta entre as entradas observadas | 31/31 | 31/31 |
| Saída correta entre as saídas observadas | 22/27 | 27/27 |
| Movimentos com o acesso correto | 53/58 | 58/58 |
| Pares de entrada e saída corretos | 13/17 | 17/17 |

Na execução original, os centros dos IDs 7, 10, 18, 21 e 24 passaram entre 1,61 e 6,45 px para lá do extremo do segmento de saída. A [verificação geométrica original](comparison/task6/baseline/exit_lines.csv) documenta as distâncias. Os restantes acessos conservaram as contagens. As [tabelas originais](comparison/task6/baseline/) foram guardadas juntamente com a configuração e a imagem da cena. Os [CSV atuais](comparison/task6/) usam a linha revista.

## Tempos de percurso e de espera

Para o percurso, a referência é a diferença entre os fotogramas de saída e entrada dividida pelos FPS do respetivo vídeo. A alteração da linha aumentou a cobertura de **12/17** para **16/17**, com MAE de **0,023 s** nesta segunda amostra. A entrada sustentada do pesado ID 8 no vídeo 000 recuperou o último percurso. A cobertura final é **17/17**, com **MAE de 0,022 s**. O pesado demorou cerca de 3,17 s entre SO e SE. A regra foi desenvolvida com este caso e a diferença inferior a um fotograma em relação à referência não mede a precisão independente do método.

Para a espera, observou-se o último comprimento de carro antes da linha, de acordo com o [critério da tarefa 5](TAREFA_5.md). Marcou-se visualmente o início do avanço lento ou da paragem mantida durante cerca de meio segundo. O tempo termina na entrada. O valor `free` indica passagem livre e equivale a zero. Uma espera não anotada fica fora do cálculo.

| Amostra | MAE |
|---|---:|
| Espera individual, 18 veículos | 0,063 s |
| Apenas as quatro esperas positivas | 0,286 s |
| Médias de espera por acesso, sete grupos com o mesmo peso | 0,081 s |

As [médias por acesso](comparison/task6/waiting.csv) usam os mesmos IDs dos dois lados da comparação. Catorze passagens livres reduzem o erro global. A maior diferença individual ocorreu no ID 16 do 005. A revisão visual marcou o início no fotograma 170 e estimou 2,34 s, enquanto o programa estimou 2,92 s. O movimento lento torna difícil fixar o primeiro instante de espera. A amostra de quatro esperas positivas é pequena e só abrange a zona visível junto ao acesso.

Numa [amostra adicional de oito esperas positivas](annotations/waiting_review.csv) no vídeo 000, selecionaram-se candidatos que o sistema tinha classificado como espera. A revisão visual marcou um intervalo de início com largura de oito fotogramas e um fotograma aproximado de entrada. O programa produziu oito estimativas, das quais **sete ficaram dentro do intervalo de referência**. O MAE em relação ao ponto médio do intervalo foi de **0,089 s**. A [tabela adicional](comparison/task6/waiting_review.csv) mostra cada intervalo e o tempo previsto. A seleção a partir das previsões serve para avaliar a duração em exemplos positivos observados e não mede quantas esperas o sistema nunca sinalizou. Estas anotações foram feitas pelo assistente com acesso às previsões.

Os valores em milésimos de segundo permitem reproduzir os cálculos. A cerca de 30 FPS, um fotograma representa aproximadamente 0,033 s. A resolução temporal, a cobertura parcial das durações, o conhecimento prévio das previsões e o ajuste na própria amostra limitam as conclusões.

## Revisão independente

Para verificar os resultados sem acesso às previsões, um segundo anotador pode usar os [vídeos originais](data/videos/) e as [imagens de configuração](results/). Registar primeiro o acesso, o sentido e o fotograma de passagem com índices a partir de zero. Para a espera, registar o início do movimento lento na zona definida na tarefa 5 ou marcar passagem livre. Associar os registos aos IDs previstos só depois de terminar a anotação. Para ampliar a avaliação, incluir mais veículos com espera positiva e anotar a continuidade em excertos com oclusões ou veículos próximos. O efeito da correção do acesso SE precisa de uma amostra independente da mesma câmara para avaliar a generalização.

## Reproduzir a avaliação

A partir da pasta do mini-projeto, ativar o ambiente indicado na [tarefa 4](TAREFA_4.md). Os dados necessários à avaliação estão em `results/video_000`, `video_005` e `video_011`. Os CSV de avaliação estão incluídos em [comparison/task6](comparison/task6/).

```bash
python -m experiment.evaluate
```

O [programa](experiment/evaluate.py) lê os resultados guardados e não volta a executar o detetor. Com outra execução, conferir a correspondência dos IDs de [traffic.csv](annotations/traffic.csv) antes de comparar os tempos e acessos. Os IDs podem mudar. Para preservar a avaliação original, usar por exemplo `python -m experiment.evaluate --results outra-execucao --output outra-avaliacao`.
