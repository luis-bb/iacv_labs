#set document(title: "Tráfego em rotundas · Tarefas 4–6", author: "CVC · Mini-projeto")
#let ink = rgb("202b30")
#let wine = rgb("8c3631")
#let grey = rgb("515b5c")
#let rule = rgb("c8c3b9")
#let paper = rgb("fcfaf5")
#let sans = ("Gill Sans", "Libertinus Sans")
#let serif = ("Baskerville", "Libertinus Serif")
#let label(body) = text(font: sans, size: 8.6pt, tracking: 1.15pt, fill: wine, upper(body))
#let fine(body) = text(font: sans, size: 9.6pt, fill: grey, body)
#let head(body) = { v(8pt); block(text(size: 17pt, fill: wine, body)); v(5pt) }
#let title(task, body) = {
  label(task)
  v(6pt)
  block(text(size: 32pt, body))
  v(9pt)
}
#let lead(body) = { block(text(14pt, body)); v(8pt) }
#let note(body) = { v(3pt); block(fine(body)) }
#let tab(cols, aligns, ..cells) = {
  set text(font: sans, size: 10.3pt)
  set par(leading: 0.45em)
  table(columns: cols, align: aligns, inset: (x: 5pt, y: 6.1pt),
    stroke: (x, y) => (bottom: if y == 0 {0.8pt + ink} else {0.35pt + rule}),
    ..cells)
}
#let metric(n, name) = stack(dir: ttb, spacing: 4pt, text(31pt, fill: wine, n), fine(name))
#set page(paper: "a4", fill: paper, margin: (x: 21mm, top: 24mm, bottom: 23mm),
  header: [#label[CVC] #h(6pt) #fine[Visão por computador] #h(1fr) #fine[Mini-projeto  /  2026–27]
    #v(3pt)#line(length: 100%, stroke: 0.5pt + rule)],
  footer: [#line(length: 100%, stroke: 0.5pt + rule)
    #v(3pt)#fine[Tráfego em rotundas  ·  Tarefas 4–6] #h(1fr) #context label(counter(page).display("01"))])
#set text(font: serif, lang: "pt", region: "PT", size: 12.6pt, fill: ink)
#set par(leading: 0.71em, spacing: 0.83em)
#show raw: set text(font: ("Menlo", "DejaVu Sans Mono"), size: 9pt)

#label[Apontamentos técnicos   /   Tarefas 4–6]
#v(13pt)
#text(size: 43pt)[Tráfego em rotundas]
#v(1pt)
#text(size: 22pt, style: "italic", fill: wine)[Dos percursos individuais à avaliação do sistema]
#v(17pt)
#image("figuras/scene.jpg", width: 100%, alt: "Rotunda 005 com quatro acessos e a ilha central.")
#note[*Fig. 1*   Vídeo 005, fotograma inicial. As linhas verdes marcam as entradas e as laranja as saídas. As siglas identificam os acessos segundo a orientação da imagem.]
#v(1fr)
#lead[O sistema seguiu 118 trajetórias em três vídeos. Em 77 casos conseguiu identificar a entrada, a saída e o tempo passado dentro da rotunda.]
#grid(columns: (1fr, 1fr, 1fr), metric[89][entradas registadas], metric[97][saídas registadas], metric[77][esperas avaliáveis])
#v(1fr)
#fine[Os valores referem-se à execução completa de 1 873 fotogramas com o modelo base. A avaliação visual abrange uma amostra destes movimentos.]
#pagebreak()

#title[Tarefa 4   /   Percursos][Quando é que um veículo entra?]
#lead[O centro do veículo tem de atravessar o segmento da faixa no sentido previsto. A posição da ilha central permite distinguir o lado interior do exterior.]
#grid(columns: (1.45fr, 1fr), gutter: 15pt,
  [#image("figuras/check_6.jpg", width: 100%, alt: "Sequência da entrada e da saída do carro branco.")
   #note[*Fig. 2*   Vídeo 005, ID 6. Em cima, entrada SE. Em baixo, saída SO. A coluna central mostra a passagem, com oito fotogramas de intervalo para cada lado.]],
  [#label[O carro branco]
   #v(8pt)
   #tab((1fr,auto),(left,right),[Evento],[Instante],[Entrada],[2,435 s],[Saída],[15,399 s])
   #v(8pt)
   #metric[12,964 s][tempo dentro da rotunda]
   #v(7pt)
   #fine[O carro já estava junto à linha no início do vídeo. Conhecemos a duração do percurso, mas não sabemos quando começou a espera.]])
#head[Como se localiza o cruzamento]
As posições de cada ID são ordenadas por fotograma. Usam-se os centros observados no referencial da primeira imagem, para que o movimento do drone no vídeo 000 não desloque as linhas em relação à estrada.

A distância com sinal indica de que lado da linha está o centro. Se passar de −2 para +3 píxeis, interpolamos a posição e o instante da passagem, admitindo movimento uniforme. Confirmamos que o ponto está entre os extremos da linha e que o veículo saiu da faixa de tolerância, de 5% do comprimento de referência de cada lado.
#v(1fr)
#block(width: 100%, height: 58pt)[
  #place(top + left, dx: 4%, dy: 27pt, line(length: 50%, stroke: 1pt + grey))
  #place(top + left, dx: 24%, dy: 5pt, line(end: (0pt, 44pt), stroke: 1pt + wine))
  #for (x, t) in ((4%, "−2 px"), (54%, "+3 px")) {
    place(top + left, dx: x - 3pt, dy: 24pt, circle(radius: 3pt, fill: ink))
    place(top + left, dx: x - 10pt, dy: 8pt, fine(t))
  }
  #place(top + left, dx: 24% - 3pt, dy: 24pt, circle(radius: 3pt, fill: wine))
  #place(top + left, dx: 26%, dy: 36pt, fine[linha de entrada])
  #place(top + left, dx: 63%, dy: 10pt, block(width: 37%)[#fine[O centro percorre 2 dos 5 px até à linha. A passagem ocorre a 40% do intervalo entre os dois fotogramas.]])
]
#v(1fr)
#tab((1fr,auto,auto,auto,auto,auto,auto),(left,right,right,right,right,right,right),
 [Vídeo],[IDs],[Completos],[Só entrada],[Só saída],[Sem evento],[Ambíguos],
 [000],[89],[62],[5],[16],[6],[0],
 [005],[23],[12],[5],[4],[2],[0],
 [011],[6],[3],[2],[0],[1],[0],
 [*Total*],[*118*],[*77*],[*12*],[*20*],[*9*],[*0*])
#note[Uma lacuna superior a 0,5 s impede a ligação direta entre observações. A execução anterior registou 90 IDs no vídeo 000, mais um do que nesta execução. Um veículo pode originar vários IDs.]
#pagebreak()

#title[Tarefa 5   /   Estatísticas][Contagens e tempo de espera]
#lead[Cada ID conta uma vez por sentido, mesmo que oscile sobre a linha. Um veículo já dentro da rotunda no início da gravação pode contribuir apenas com uma saída.]
#image("figuras/wait_16.jpg", width: 100%, alt: "Quatro instantes da aproximação do veículo 16 à entrada NE.")
#note[*Fig. 3*   Vídeo 005, acesso NE. O ID 16 começa a avançar lentamente aos 5,105 s e cruza a linha aos 8,021 s. A espera estimada é de 2,916 s. O percurso até à saída SO demora mais 8,906 s.]
#head[O que se considera espera]
No último comprimento de carro antes da linha, procura-se a primeira janela de pelo menos 0,5 s com velocidade média até meio comprimento de carro por segundo. A espera mede-se desde o início dessa janela até à entrada. No vídeo 005, o limite é 36 px/s.

Uma passagem livre vale zero. Se a trajetória começar dentro da zona, houver uma lacuna superior a 0,2 s ou o instante de entrada for ambíguo, a espera fica fora da média.
#v(1fr)
#head[Resultados por acesso]
#tab((1fr,1fr,1fr,1fr,1.35fr,1.25fr),(left,left,right,right,right,right),
 [Vídeo],[Acesso],[Entradas],[Saídas],[Amostras],[Espera média],
 [000],[NO],[22],[20],[22],[0,106 s],
 [],[NE],[16],[17],[15],[0,336 s],
 [],[SE],[10],[22],[10],[0,266 s],
 [],[SO],[19],[19],[18],[0,096 s],
 [005],[NO],[1],[1],[1],[3,252 s],
 [],[NE],[4],[3],[2],[1,458 s],
 [],[SE],[3],[8],[2],[0,925 s],
 [],[SO],[9],[4],[2],[0,000 s],
 [011],[N],[1],[2],[1],[0,000 s],
 [],[E],[4],[0],[4],[0,000 s],
 [],[S],[0],[1],[0],[—])
#note[No vídeo 005, só 7 das 17 entradas permitem estimar a espera. A fila pode prolongar-se para além da zona visível. O travessão indica ausência de amostras.]
#pagebreak()

#title[Tarefa 6   /   Protocolo][Como avaliámos os resultados]
#lead[A avaliação distingue três perguntas. O detetor localizou o veículo? O seguidor manteve o mesmo ID? O sistema reconheceu o percurso e mediu bem os tempos?]
#head[Deteção e continuidade dos IDs]
Comparámos as deteções confirmadas com 212 caixas anotadas em 33 fotogramas. Cada caixa só pode corresponder a uma deteção, com uma interseção sobre união orientada de pelo menos 50%. Aplicámos a região de interesse e as margens da cena, excluindo posições estimadas por fluxo ótico ou interpolação.
#tab((1fr,1fr,1.3fr,1fr,1fr),(left,right,right,right,right),
 [Vídeo],[Acertos],[Falsos positivos],[Falhas],[F1],
 [000],[88],[2],[5],[96,17%],
 [005],[91],[0],[2],[98,91%],
 [011],[26],[0],[0],[100,00%],
 [*Total*],[*205*],[*2*],[*7*],[*97,85%*])
#note[Precisão de 99,03% e revocação de 96,70%. O F1 combina as duas medidas após a filtragem temporal.]
Nos 27 pontos de controlo, o centro mais próximo ficou dentro do raio anotado. Os seis percursos conservaram o mesmo ID nos pontos observados. Entre dois pontos, uma troca de identidade pode passar despercebida.
#v(1fr)
#head[Revisão visual de 41 veículos]
O assistente inspecionou fotogramas da gravação original com as linhas da cena sobrepostas. As previsões já eram conhecidas. A referência é exploratória, sem revisão cega por um segundo anotador.
#tab((0.65fr,2.4fr,2.25fr),(left,left,left),
 [Vídeo],[Cobertura],[Condição observada],
 [000],[Entrada SO e saída SE¹],[Câmara móvel e pesados],
 [005],[Quatro acessos, vídeo completo],[Filas e veículos lado a lado],
 [011],[Três acessos, vídeo completo],[Menos tráfego e estacionamento])
#note[¹ No vídeo 000, a entrada SO foi revista nos fotogramas 0–134 e 640–845. Para a saída SE, usaram-se os intervalos 90–190 e 640–845. Os totais desta amostra não são os totais do vídeo completo.]
#v(1fr)
#text(fill: wine, size: 15pt, style: "italic")[A linha revista recuperou as cinco saídas em falta na revisão inicial. As duas configurações foram avaliadas nos mesmos 58 movimentos.]
#pagebreak()

#title[Tarefa 6   /   Resultados][Correção da saída SE]
#lead[No vídeo 005, a linha original contou três das oito saídas SE. O extremo foi estendido de (772, 697) para (763, 704). A linha revista recuperou as cinco saídas em falta.]
#let dots(n, col) = {
  for i in range(8) {
    box(width: 27pt, circle(radius: 7pt, stroke: 0.8pt + col, fill: if i < n {col} else {none}))
  }
}
#v(6pt)
#grid(columns: (1fr, 225pt, 25pt), rows: (24pt,24pt,24pt), align: horizon,
 [Referência visual], dots(8,ink), [*8*],
 [Linha original], dots(3,wine), [*3*],
 [Linha revista], dots(8,ink), [*8*])
#note[*Fig. 4*   Cada círculo representa uma saída observada. Os círculos vazios indicam omissões.]
#v(7pt)
#tab((1.5fr,1fr,1fr,1fr,1fr,1fr),(left,right,right,right,right,right),
 [ID],[7],[10],[18],[21],[24],
 [Fotograma],[96],[170],[336],[424],[493],
 [Além da linha],[5,35 px],[5,06 px],[1,61 px],[6,45 px],[4,13 px])
#note[Os fotogramas e as distâncias referem-se à geometria original. O ajuste foi testado na mesma amostra usada para diagnosticar as omissões.]
#v(1fr)
#head[Precisão dos tempos e cobertura]
O erro absoluto médio (MAE) é a média das diferenças em valor absoluto entre o sistema e a referência. Uma duração em falta reduz a cobertura e fica fora do cálculo do erro.
#tab((1.8fr,1.45fr,1fr),(left,left,right),
 [Medição],[Amostra],[MAE],
 [Contagens por acesso e sentido],[16 de 16 exatas],[0 veículos],
 [Tempo de percurso],[17 de 17 medidos],[0,022 s],
 [Espera individual],[18 veículos],[0,063 s],
 [Só esperas positivas],[4 veículos],[0,286 s],
 [Espera média por acesso],[7 grupos],[0,081 s])
#v(1fr)
Os 17 percursos revistos têm agora os dois acessos corretos. A regra de entrada sustentada recuperou o percurso do pesado ID 8 no vídeo 000 em cerca de 3,17 s.
#note[Uma imagem equivale a cerca de 0,033 s. Nos mesmos 12 percursos medidos antes e depois do ajuste, o MAE foi de 0,018 s em ambas as configurações. Na espera, as 14 passagens livres reduzem o erro médio global.]
#pagebreak()

#title[Guia de reprodução   /   Ficheiros][Onde encontrar o trabalho]
#lead[As tarefas 4 a 6 usam os resultados do seguimento. Para repetir a análise de um vídeo com o ficheiro de trajetórias já guardado, basta começar na tarefa 4.]
#head[Código e documentação]
#tab((1.4fr,1.5fr),(left,left),
 [Ficheiro ou pasta],[Função],
 [`roundabout/journeys.py`],[Cruzamentos e tempos de percurso],
 [`roundabout/analytics.py`],[Contagens e estimativas de espera],
 [`experiment/evaluate.py`],[Avaliação quantitativa],
 [`annotations/traffic.csv`],[Referência de 41 veículos],
 [`comparison/task6/`],[Tabelas de avaliação e revisões adicionais],
 [`TAREFA_4.md`, `TAREFA_5.md`, `TAREFA_6.md`],[Métodos, parâmetros e exemplos])
#head[Dados de cada vídeo]
A pasta local `results/` contém uma subpasta por vídeo. O ficheiro `tracks.csv` guarda as posições. A tarefa 4 produz `events.csv` e `journeys.csv`. A tarefa 5 acrescenta `gates.csv`, `vehicles.csv` e `trajectories.csv`. O Git inclui as tabelas, as figuras e os dados necessários à avaliação dos três vídeos. O ambiente `.venv/` e os vídeos gerados ficam locais.
#v(1fr)
#head[Executar a partir da pasta do mini-projeto]
#fine[Com o ambiente ativo e as dependências instaladas, executar o primeiro comando apenas se for preciso gerar os dados das três sequências. Repetir os dois seguintes para 000, 005 e 011.]
#block(width: 100%, fill: rgb("efece4"), inset: 10pt)[
#set text(size: 10pt)
#show raw: set text(size: 8.2pt)
```
python main.py --device cpu --no-video --results results
python -m roundabout.journeys results/video_005/tracks.csv configs/video_005.json
python -m roundabout.analytics results/video_005 configs/video_005.json
```
]
#fine[Se o seguimento for repetido, conferir primeiro os IDs em `annotations/traffic.csv`. Podem mudar entre execuções. Para conservar as tabelas originais, usar uma pasta de avaliação diferente.]
#block(width: 100%, fill: rgb("efece4"), inset: 10pt)[
```
python -m experiment.evaluate --output results/revisao
```
]
#v(1fr)


#pagebreak()
#title[Tarefa 6   /   Revisão adicional][O pesado e as esperas em vídeo]
#image("figuras/replay_tarefas_4-6.jpg", width: 100%, alt: "Fotogramas da entrada e saída do pesado, e de um veículo na zona de espera.")
#note[*Fig. 5*   Reprodução da entrada SO e da saída SE do pesado, seguida de uma espera na entrada SE. A sequência animada está disponível em `apontamentos/figuras/`.]
#head[O que mudou no percurso]
O pesado de ID 8 ocupou a linha SO enquanto estava parado. A caixa de deteção saltou entre posições no veículo. Os cruzamentos dos fotogramas 60 e 65 foram breves. O movimento sustentado a partir do fotograma 85 permitiu atribuir um percurso de cerca de 3,17 s. A espera desse pesado ficou sem estimativa fiável.
#head[Continuidade nos pontos revistos]
Dos 51 pontos anotados, 47 tiveram correspondência e 9 dos 10 casos mantiveram o ID em todos os pontos anotados. Os quatro pontos sem correspondência são do pesado parado. Trata-se de uma verificação exploratória em pontos selecionados.
#head[Oito esperas adicionais]
As oito esperas positivas adicionais foram selecionadas entre as previsões no vídeo 000. Sete estimativas ficaram dentro do respetivo intervalo visual. O erro absoluto médio face ao ponto médio dos intervalos foi 0,089 s. A seleção limita a análise aos candidatos detetados.
