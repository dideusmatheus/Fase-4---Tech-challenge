# Exploração do vídeo de teste (Etapa 1 - Análise de Vídeo)

Registro do que foi observado no vídeo antes de configurar a análise.

## Fonte

| Item | Valor |
|---|---|
| Título | BEST Knee Strengthening Exercises for Beginners [Fix Knee Pain] |
| Canal | Tone and Tighten |
| Publicação | 08/01/2026 |
| Link | https://www.youtube.com/watch?v=rsSV_lqbEVo |
| Licença | Padrão do YouTube (sem Creative Commons): usar só para fins acadêmicos, com citação, sem redistribuir o arquivo |
| Arquivo local | `data/videos/exercicio2.mp4` (versionado por decisão do autor; a licença não autoriza redistribuição, então remova-o se for reutilizar o repositório) |
| Formato usado | 11 min 39 s, 1280x720, 24 fps, narração em inglês |

Para baixar de novo: `python -m yt_dlp -f "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]" -o "data/videos/exercicio2.%(ext)s" <link>`
(o `yt-dlp` e o `ffmpeg` não fazem parte do `requirements.txt`).

## Exercícios do vídeo

| Trecho (aprox.) | Exercício | Uso |
|---|---|---|
| 1:46 - 2:46 | Agachamento na cadeira | **Analisado (A)**: vista lateral, ciclos claros de flexão do joelho |
| 3:00 - 3:55 | Extensão terminal do joelho | Não usado: câmera quase de frente |
| 4:05 - 5:05 | Elevação lateral da perna | Não usado: vista de frente |
| 5:16 - 6:17 | Levantamento terra em uma perna | **Analisado (B)** pelo ângulo do quadril da perna de apoio |
| 6:30 - 7:00 | Ponte de glúteos (duas pernas) | **Analisado (C)** pelo ângulo do quadril |
| 7:00 - 8:35 | Ponte em uma perna e concha | Não usado |
| 8:50 - 9:45 | Prancha lateral | Não usado |
| 10:00 - 10:56 | Elevação da perna estendida | **Analisado (D)**: o joelho deve permanecer estendido; as elevações são contadas pelo quadril |

## Observações da conferência nos quadros

- O vídeo é **editado, com cortes de câmera**. No agachamento há cortes em 2:28, 2:32 e 2:36; o de 2:36 salta de
  "em pé" para o meio de outro agachamento, e essa repetição é descartada.
- Na elevação da perna, a perna de apoio fica dobrada e também aparece por inteiro, por isso a perna analisada é fixada
  na configuração. Em alguns instantes o modelo confunde os dois joelhos (menos de 1 s, sem efeito nos desvios).
- A pessoa é um profissional demonstrando os exercícios corretamente, e não um paciente.
