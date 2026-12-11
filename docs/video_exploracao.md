# Exploração do vídeo de teste (Etapa 1 - Análise de Vídeo)

Registro do que foi observado no vídeo antes de construir a análise.

## Fonte

| Item | Valor |
|---|---|
| Título | Early knee exercises – part 1 |
| Canal | CUHNHS (Cambridge University Hospitals NHS) |
| Publicação | 18/08/2020 |
| Link | https://www.youtube.com/watch?v=AmpUL3sOz5g |
| Licença | Padrão do YouTube (sem Creative Commons): usar só para fins acadêmicos, com citação, sem redistribuir o arquivo |
| Arquivo local | `data/videos/exercicio.mp4` (versionado por decisão do autor; os direitos são do CUHNHS e a licença não autoriza redistribuição, então remova-o se for reutilizar o repositório) |

## Propriedades técnicas

| Propriedade | Valor |
|---|---|
| Duração | 3 min 52 s |
| Resolução e taxa | 1280x720, 25 fps (~5.800 quadros) |
| Áudio | AAC, 44,1 kHz, estéreo, em inglês |
| Câmera | Fixa, o tempo todo |

## Estrutura (tempos aproximados, margem de ±2 s)

| Trecho | Tempo | O que acontece | Uso na análise |
|---|---|---|---|
| Introdução | 0:00 - 1:15 | O fisioterapeuta fala para a câmera, de frente | Sem exercício; serve à análise de áudio |
| **Exercício A** | 1:15 - 1:55 | Flexão do joelho deitada, com uma toalha sob o pé (o calcanhar desliza), em ciclos | **Analisado**: ângulo do joelho e repetições |
| Repouso | 1:55 - 2:23 | Deitada, pernas estendidas, sem movimento | Entra como pausa |
| **Exercício B** | 2:23 - 3:10 | Pega a toalha, enrola e a coloca sob o joelho; pressiona o joelho contra a toalha e depois ergue a perna estendida | **Analisado**: o joelho deve permanecer estendido |
| **Exercício C** | 3:10 - 3:36 | Sentada na beira da maca, estende o joelho e volta | **Analisado**: ângulo do joelho e repetições |
| Encerramento | 3:36 - 3:52 | O fisioterapeuta fala para a câmera | Sem exercício; serve à análise de áudio |

Observações:
- Em torno de 2:52 há uma transição escura (fade) entre partes do Exercício B.
- Quem faz os exercícios (uma mulher) é diferente de quem fala (o fisioterapeuta).
- A pessoa aparece **de lado, com o corpo inteiro visível**, o que é adequado para medir o ângulo do joelho em 2D.
  Só uma perna fica bem visível; a outra fica parcialmente escondida, então a **simetria entre as pernas não é
  calculável** neste vídeo.

Ajustes feitos depois de conferir a análise nos quadros reais:
- O Exercício B é analisado a partir de **2:33 (153 s)**: antes disso a paciente ainda está posicionando a toalha, com o
  joelho dobrado, o que não é o exercício.
- Quadros escuros (o fade de 2:52 e o corte de 3:11) são ignorados: a pose sai errada neles.
- No Exercício C o tornozelo sai pela borda inferior do quadro quando o joelho dobra, então o ângulo de flexão ali é aproximado.

## Áudio

Há fala em boa parte do vídeo, com pausas. Os maiores silêncios (acima de 5 s) ocorrem aproximadamente em
1:41 - 1:57 (16 s), 2:16 - 2:25 (9 s), 2:41 - 2:53 (12 s) e 3:05 - 3:11 (6 s). Isso foi medido com o ffmpeg (`silencedetect`, -38 dB).

## Decisões para a análise

- Analisar os exercícios A, B e C (de 1:15 a 3:36), ignorando a introdução e o encerramento.
- Ângulo medido: quadril - joelho - tornozelo, no lado da perna mais visível.
- A pessoa que se exercita é diferente do narrador: o detector deve ignorar quadros sem a paciente em cena.
