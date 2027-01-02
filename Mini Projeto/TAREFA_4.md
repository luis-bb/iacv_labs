# Tarefa 4 — Percursos e acessos à rotunda

Uma trajetória diz onde esteve um veículo em cada fotograma. Para identificar o percurso, procuramos o instante em que o centro do veículo atravessa uma linha de entrada e, mais tarde, uma linha de saída. A diferença entre os dois instantes é o tempo passado dentro da rotunda.

O módulo [journeys.py](roundabout/journeys.py) lê o CSV de seguimento da tarefa 3 e o JSON da tarefa 1. Funciona de forma independente e usa apenas a biblioteca padrão do Python. Cada execução trata um vídeo, porque tanto os IDs como as coordenadas pertencem a uma cena específica.

## Experimentar com dados já guardados

Na pasta que contém o [main.py](main.py), criar o ambiente uma vez com `uv venv --python 3.12 .venv`. Ativar com `source .venv/bin/activate` em macOS/Linux ou `.\.venv\Scripts\Activate.ps1` em PowerShell. Se o ambiente já existir, basta ativá-lo.

```bash
python -m roundabout.journeys comparison/video_005_base.csv configs/video_005.json --output results/clip_005
```

Abrir `events.csv` e `journeys.csv` na pasta indicada. Sem `--output`, os dois ficheiros ficam junto ao CSV de origem. Usar uma pasta por sequência e por variante, pois uma nova execução substitui os dois resultados.

O [excerto 005](comparison/video_005_base.csv) cobre os fotogramas 459 a 518. No ID 2, o centro passa de (322,78 px, 528,26 px) para (318,82 px, 531,18 px) entre os fotogramas 461 e 462. O segmento atravessa a linha de saída SO definida em [video_005.json](configs/video_005.json). O programa estima a saída aos 15,399 s. Como a entrada não aparece no excerto, o estado é `exit_only` e a duração fica em branco.

## Processar uma sequência completa

Se já houver um `tracks.csv` completo, executar apenas o último comando com os caminhos correspondentes. Para gerar os dados desde o início, seguir a [instalação do projeto](README.md) ou executar no ambiente ativo, a partir da raiz do mini-projeto,

```bash
uv pip install -r requirements.txt
python main.py data/videos/video_005.mp4 --device cpu --no-video --results results
python -m roundabout.journeys results/video_005/tracks.csv configs/video_005.json
```

Repetir com 000 e 011, mudando o número em todos os caminhos. Omitir `--no-video` para gerar também os vídeos de deteção e seguimento. Para verificar um evento, procurar o ID no vídeo de seguimento e comparar a sua posição com a linha desenhada em `scene.jpg`. Os IDs de um excerto podem diferir dos da sequência completa.

## Como se reconhece uma passagem

1. **Ordenar as posições.** Para cada ID, `read_tracks` ordena os centros observados por fotograma. Usa `ref_x` e `ref_y`, pois as linhas foram desenhadas no referencial do primeiro fotograma. Isto é especialmente importante no vídeo 000, em que o drone se move.
2. **Determinar o sentido.** Para uma linha de A a B, o sinal do produto vetorial entre AB e AP indica de que lado está o ponto P. Dividir pelo comprimento de AB dá a distância com sinal em píxeis. O centro da ilha indica o lado interior. Numa entrada o veículo desloca-se para esse lado, numa saída afasta-se dele. Assim, a ordem dos extremos no JSON é indiferente.
3. **Localizar o cruzamento.** Orientamos o sinal para que a passagem válida vá de negativo para positivo. Se as distâncias forem −2 e +3 px, o centro atingiu a linha a 2/5 do intervalo entre as observações, admitindo movimento uniforme. Usamos essa fração para interpolar a posição e o tempo. A projeção do ponto sobre AB tem de ficar entre A e B, para excluir cruzamentos no prolongamento da linha.
4. **Confirmar o movimento.** O veículo tem de ser observado antes e depois de uma faixa em torno da linha. A margem de cada lado é 5% de `car_length`, ou 3,6 px no vídeo 005. Só voltamos a aceitar uma passagem quando o centro regressa ao lado inicial para lá da margem. No excerto 000, o ID 6 oscila junto à entrada SO. A regra conserva uma única entrada no fotograma 699.
5. **Associar os eventos.** Ordenamos os cruzamentos do mesmo ID por tempo. Uma entrada seguida de uma saída permite calcular `travel_s = exit_s - entry_s`. Um veículo pode entrar e sair pelo mesmo acesso. Não se juntam IDs diferentes.

A margem de 5% é uma escolha inicial a verificar na tarefa 6. Uma margem excessiva pode perder passagens junto aos limites da imagem. Usamos apenas posições `observed` para confirmar o movimento. Entre duas observações separadas por até 0,5 s, o segmento é uma aproximação e assinalamos os fotogramas em falta. Acima desse intervalo, o limite por omissão do seguidor, interrompemos a pesquisa de cruzamento e evitamos atribuir uma duração através da lacuna.

## Ler os resultados

**events.csv** guarda uma linha por passagem confirmada. Inclui `track_id`, acesso (`gate`), sentido (`kind`), primeiro fotograma observado sobre a linha ou do lado de destino (`frame`), instante interpolado (`time_s`) e `gap`. O valor 1 indica observações não consecutivas no cruzamento. O instante pode ser ligeiramente anterior ao fotograma indicado.

**journeys.csv** guarda uma linha por ID com `status`, `entry_gate`, `entry_s`, `exit_gate`, `exit_s` e `travel_s`. O campo `track_id` permite recuperar a trajetória no CSV original.

| Estado | Interpretação |
|---|---|
| complete_recovered | Entradas repetidas no mesmo acesso, com incursões breves seguidas de uma entrada sustentada e de uma saída. |
| complete | Uma entrada e uma saída posterior, sem lacuna longa entre ambas. |
| entry_only | Só há uma entrada confirmada. |
| exit_only | Só há uma saída confirmada. |
| unknown | Nenhum cruzamento confirmado. |
| ambiguous | Ordem inválida, eventos a mais ou lacuna longa durante o percurso. Os eventos individuais continuam disponíveis para inspeção. |

Só os percursos completos têm duração. Um campo vazio significa informação insuficiente. Para a tarefa 5, as passagens individuais permitem contar, por exemplo, uma saída observada mesmo quando o veículo já estava na rotunda no início da gravação.

## Verificação

Nos excertos do modelo base em [comparison](comparison/), o módulo produziu cinco eventos no 000, quatro no 005 e nenhum no 011. Nenhum destes excertos curtos contém um par confirmado para o mesmo ID. Estes resultados servem para testar o código. Para medir a precisão, é necessário comparar as passagens e durações com anotações manuais nas sequências completas.


## Recuperar uma entrada repetida

No vídeo 000, o pesado de ID 8 permaneceu sobre a linha SO. A deteção saltou entre a frente do veículo e uma posição mais recuada e gerou cruzamentos nos fotogramas 60, 65 e 85. O código conserva os três eventos para diagnóstico. Se houver apenas entradas repetidas no mesmo acesso antes de uma saída, cada tentativa anterior tem de regressar ao lado inicial em até 0,2 s sem avançar um comprimento de carro. A entrada final tem de permanecer do lado interior pelo menos 0,2 s e avançar pelo menos um comprimento de carro. A regra rejeita falta de observações suficientes e lacunas longas.

Com esta regra, só o ID 8 mudou nos três vídeos. A entrada estimada ficou em 2,827 s e a saída em 5,995 s, para **cerca de 3,17 s** dentro da rotunda. A revisão visual de fotogramas estabilizados corrobora a escolha do avanço final. A duração tem a incerteza inerente ao centro de uma caixa variável e à resolução de cerca de 30 FPS. Ver [reprodução visual](apontamentos/figuras/replay_tarefas_4-6.gif).
