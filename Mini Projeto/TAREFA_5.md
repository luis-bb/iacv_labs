# Tarefa 5 — Estatísticas de tráfego

A [tarefa 4](TAREFA_4.md) identifica os cruzamentos e calcula o tempo entre a entrada e a saída. A tarefa 5 usa esses resultados para contar veículos por acesso, associar cada trajetória ao respetivo percurso e estimar a espera antes da entrada.

## Executar

Com o ambiente da [tarefa 4](TAREFA_4.md) ativo, executar na pasta do mini-projeto. O módulo [analytics.py](roundabout/analytics.py) usa apenas a biblioteca padrão e os dados já calculados.

```bash
python -m roundabout.analytics results/video_000 configs/video_000.json
python -m roundabout.analytics results/video_005 configs/video_005.json
python -m roundabout.analytics results/video_011 configs/video_011.json
```

A pasta de cada vídeo deve conter `tracks.csv`, `events.csv` e `journeys.csv` da mesma execução. A pasta de resultados é local e está excluída do Git. Numa instalação nova, seguir primeiro as instruções de processamento completo da tarefa 4. Cada execução escreve três CSV na pasta indicada e substitui apenas os resultados anteriores da tarefa 5.

| Ficheiro | Unidade | Campos principais |
|---|---|---|
| `gates.csv` | Um acesso | Entradas, saídas, número de esperas avaliáveis e média em segundos |
| `vehicles.csv` | Um ID | Acessos, instantes, tempo de percurso, espera e estado das estimativas |
| `trajectories.csv` | Uma posição de um ID | Fotograma, tempo, centro no referencial da cena, origem da posição, acessos e duração do percurso |

## Como contar

Contamos entradas e saídas separadamente. Um veículo já dentro da rotunda no primeiro fotograma pode contribuir com uma saída. O tempo de percurso só existe quando a tarefa 4 confirmou o par de eventos. Nesse caso, `travel_s` é o instante de saída menos o instante de entrada.

A unidade de contagem é um ID por sentido em cada vídeo. Se a mesma linha gerar vários eventos para o mesmo ID, conta-se uma única passagem. Se houver dois acessos diferentes para o mesmo sentido, não se atribui esse movimento a nenhum deles. A regra pressupõe uma visita por ID. Uma troca de identidade ou fragmentação na tarefa 3 ainda pode afetar as contagens.

No vídeo 000, o pesado com ID 8 gerou três entradas SO enquanto ocupava a linha. Conta uma entrada SO e uma saída SE. A [regra da tarefa 4](TAREFA_4.md#recuperar-uma-entrada-repetida) permite recuperar um percurso de cerca de 3,17 s. A oscilação do centro durante a aproximação torna a velocidade pouco fiável, pelo que a espera fica em branco com o estado `unstable_approach`.

## Como estimar a espera

Medimos a espera **no último comprimento de carro antes da linha de entrada**. A câmara nem sempre mostra a fila inteira. O comprimento de referência é o valor `car_length` de cada cena, em píxeis. A distância à linha é medida na perpendicular. O veículo já tem um acesso atribuído pela tarefa 4.

1. Partimos do instante de entrada e recuamos nas posições observadas até encontrar o limite exterior da zona. Usamos `ref_x` e `ref_y` para compensar o movimento da câmara.
2. Dentro da zona, procuramos a primeira janela de pelo menos 0,5 s em que o deslocamento do centro dividido pelo tempo seja inferior ou igual a 0,5 comprimentos de carro por segundo. No vídeo 005, com 72 px por carro, o limiar é 36 px/s.
3. A espera começa no início dessa janela e termina quando o centro cruza a linha. Inclui o avanço lento até entrar. Sem uma janela lenta, uma aproximação observada por inteiro contribui com zero.
4. Para cada acesso, dividimos a soma das esperas válidas pelo número de veículos avaliáveis, incluindo os zeros. Se não houver amostras, a média fica em branco.

| `wait_status` | Interpretação | Entra na média? |
|---|---|---|
| waiting | Movimento lento ou paragem antes da entrada | Sim |
| free | Aproximação observada sem lentidão suficiente | Sim, com zero |
| partial | A trajetória começa dentro da zona | Não |
| gap | Mais de 0,2 s sem observações na aproximação | Não |
| ambiguous | Eventos contraditórios ou instante de entrada incerto | Não |
| unstable_approach | Entrada recuperada após oscilações que afetam a velocidade de aproximação | Não |
| no_entry | Sem entrada identificada | Não |

Os limiares são hipóteses de trabalho para a tarefa 6. A espera pode incluir uma aproximação naturalmente lenta. Uma fila que comece mais atrás pode ter uma espera real superior à estimada. A média descreve apenas as entradas avaliáveis. Consultar sempre `wait_samples` em conjunto com `entries`.

## Exemplo e verificação

No vídeo 005, o ID 16 aproxima-se de NE. A primeira janela lenta começa aos 5,105 s e o centro cruza a linha aos 8,021 s. A espera estimada é 2,916 s. Depois, o veículo demora 8,906 s a percorrer a rotunda até SO. São intervalos consecutivos e medem coisas diferentes.
