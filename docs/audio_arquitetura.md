# Arquitetura da Etapa 2 — Análise de Áudio

## Fluxo

```mermaid
flowchart LR
    A[Arquivo de áudio] --> B[AcousticAnalyzer local]
    B --> C[Features acústicas]
    C --> D[Regras vocais]
    A --> E[Porta SpeechToText]
    E --> F1[AWS Transcribe]
    E --> F2[Azure Speech]
    E --> F3[faster-whisper local]
    F1 --> G[Transcript]
    F2 --> G
    F3 --> G
    G --> H[Léxico crítico local]
    G --> I[Porta TextAnalytics opcional]
    I --> J1[AWS Comprehend]
    I --> J2[Azure AI Language]
    I --> J3[Léxico/sentimento local]
    C --> K[Eventos AnomalyEvent: audio]
    D --> K
    H --> K
    J1 --> K
    J2 --> K
    J3 --> K
    K --> L[AlertEngine compartilhado]
    L --> M[alerts.jsonl + relatório]
```

`AudioDetector` depende somente das portas `SpeechToText`, `TextAnalytics` e `AcousticAnalyzer`.
Os módulos de detectores e pipelines não importam SDKs de nuvem nem faster-whisper. Os adaptadores carregam
suas dependências apenas quando são selecionados pelo registry.

## Equivalência de provedores

| Capacidade | Azure | AWS | Local |
|---|---|---|---|
| Transcrição | Azure Speech | Amazon Transcribe padrão | faster-whisper (CPU) |
| Sentimento e frases-chave | Azure AI Language | Amazon Comprehend padrão | léxico local pt-BR |
| Entidades médicas | Não implementado neste adaptador | Comprehend Medical, somente inglês | léxico crítico local |
| Características acústicas | Extração local, sem serviço Azure | Extração local, sem serviço AWS | NumPy + soundfile |

Para pt-BR, a configuração recomendada na AWS usa Transcribe padrão e Comprehend padrão. Transcribe Medical aceita
en-US/es-US; Comprehend Medical só faz reconhecimento de entidades em inglês. O código rejeita Transcribe Medical
para os demais idiomas e não chama Comprehend Medical fora de inglês.

## Troca por configuração

Copie `.env.example` para `.env` (ignorado pelo Git). Altere `AUDIO_PROVIDER_SPEECH` e `AUDIO_PROVIDER_NLP` para trocar
de nuvem sem alterar detectores ou pipelines. Opções:

- fala: `aws`, `azure`, `whisper`;
- NLP: `aws`, `azure`, `local`.

Instale apenas o extra usado:

```powershell
.venv\Scripts\python.exe -m pip install ".[aws]"
.venv\Scripts\python.exe -m pip install ".[azure]"
.venv\Scripts\python.exe -m pip install ".[whisper]"
```

`--no-cloud` bloqueia chamadas remotas e força a análise de acústica e o léxico local. Para transcrever também no modo
local, use `--provider-speech whisper` e instale o extra correspondente. O modelo Whisper pode precisar ser baixado no
primeiro uso; não são necessárias credenciais de nuvem.

## Guarda de custo e privacidade

- Áudio enviado a um provedor remoto só é transcrito quando sua duração é maior ou igual a `AUDIO_MIN_CLOUD_SECONDS`.
- `--no-cloud` impede chamadas remotas, inclusive de NLP.
- O pipeline relata separadamente se o áudio e/ou a transcrição foram enviados e indica o provedor realmente usado.
- Áudio e transcrição são gravados em `outputs/etapa2/`, ignorado pelo Git; revise a retenção local dos arquivos.
- Para AWS, o áudio é transferido para o bucket configurado em `AUDIO_BUCKET`; aplique controles de acesso e retenção
  apropriados ao bucket.

## Limitações da análise acústica

As medidas RMS, pausas, f0, jitter, shimmer, HNR e intensidade relativa são estimativas de um sinal monofônico ou
downmixed para 16 kHz. A taxa de fala acústica é um proxy baseado em picos de energia, não uma contagem de palavras.
As regras são heurísticas experimentais de triagem e não devem ser interpretadas como diagnóstico médico.
