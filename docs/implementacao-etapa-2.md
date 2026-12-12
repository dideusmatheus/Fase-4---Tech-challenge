# TAREFA: Implementar a Etapa 2 (Análise de Áudio) do MedMonitor na AWS, com arquitetura agnóstica de nuvem

## CONTEXTO DO REPOSITÓRIO
Repositório: https://github.com/dideusmatheus/Fase-4---Tech-challenge
Projeto: MedMonitor — monitoramento multimodal de pacientes (FIAP Pós Tech, Fase 4).
Stack: Python 3.12, pandas, NumPy, scikit-learn, OpenCV, MediaPipe, Ultralytics YOLOv8, pytest.
Estado atual: Etapas 1 (vídeo), 2 (áudio) e 3 (anomalias) concluídas neste branch.
Padrões já existentes que você DEVE respeitar:
- Arquitetura em camadas em src/medmonitor/ (config, core, data, preprocessing, detectors, alerts, video, reporting, pipelines).
- Contratos em core/interfaces.py: AnomalyDetector, AlertChannel.
- Modelos em core/models.py: AnomalyEvent, Alert, Severity, Modality.
- alerts/engine.py já prioriza, deduplica e atribui destinatários.
- Limiares centralizados em config/settings.py.
- pipelines/video_pipeline.py é o modelo de orquestração a ser espelhado.
- 95 testes em tests/ com pytest (69 de linha de base + 26 de áudio); nada pode quebrar.

## OBJETIVO
Implementar a Etapa 2 do enunciado:
- processar áudios de consultas médicas;
- detectar alterações vocais indicativas de condições médicas (cansaço, dificuldade respiratória);
- transcrever a fala (equivalente ao Azure Speech to Text);
- identificar termos críticos e sentimento no texto transcrito (equivalente ao Azure Text Analytics).

Executar na AWS, mas com o núcleo 100% agnóstico de nuvem: AWS, Azure e modelos locais devem ser intercambiáveis por configuração, sem alterar detectores nem pipelines.

## RESTRIÇÕES TÉCNICAS OBRIGATÓRIAS
1. O núcleo (detectors/, pipelines/, core/) NUNCA importa boto3, azure-* nem faster-whisper. Só fala com portas (Protocol).
2. Toda dependência de nuvem entra por import tardio dentro do adaptador, para que quem roda offline não precise instalá-la.
3. Áudio é um sensor independente que gera AnomalyEvent de modalidade "audio" e usa o mesmo motor de alertas. Não altere os detectores das Etapas 1 e 3.
4. Idioma padrão pt-BR. Atenção às limitações reais da AWS: Amazon Transcribe Medical só suporta en-US/es-US; Amazon Comprehend Medical só detecta entidades médicas em inglês (en-US). Portanto o caminho padrão para português é Transcribe padrão + Comprehend padrão (sentiment e key phrases), com vocabulário clínico resolvido por custom vocabulary e léxico local próprio. Transcribe Medical e Comprehend Medical devem existir como opção configurável, ativada apenas quando o idioma do áudio for inglês.
5. A análise acústica (cansaço, respiração) é feita localmente, sem nuvem e sem custo, e é ela que sustenta o diferencial do desafio.
6. Nenhum teste pode chamar a nuvem. Mockar clientes.
7. Manter o estilo do projeto: type hints, dataclasses frozen para DTOs, docstrings curtas, mensagens de terminal com o formatting.py já existente.

## PLANO DE EXECUÇÃO

Executar a implementação de forma incremental, priorizando primeiro o fluxo local e sem credenciais. Cada fase deve deixar os testes existentes passando e acrescentar testes focados para o comportamento novo. Nenhuma fase de validação deve depender de chamadas reais a serviços externos.

### Fase 0 — Preparação e linha de base
- Conferir os padrões atuais de modelos, configurações, pipelines, alertas, relatórios e testes antes de alterar código.
- Executar a suíte existente e registrar o resultado como linha de base.
- Confirmar dependências locais necessárias à análise acústica e ao Whisper, mantendo dependências de nuvem opcionais e carregadas sob demanda.
- Revisar os contratos propostos antes de implementá-los; em particular, usar `field(default_factory=dict)` para o valor padrão mutável de `TextInsights.sentiment_scores`.

**Critério de saída:** linha de base conhecida, decisões de dependências registradas e nenhuma alteração nas Etapas 1 ou 3.

### Fase 1 — Contratos, domínio e configuração
- Implementar os eventos e a modalidade de áudio, as portas e DTOs independentes de SDK e as exceções próprias.
- Adicionar configurações de áudio com modo local explícito (`--no-cloud`), sem credenciais nem importações de provedores.
- Implementar e testar a fábrica de provedores com importação tardia e erro explícito para nomes inválidos.

**Passos relacionados:** 1, 2 e 3; estrutura inicial do passo 10.

**Critério de saída:** imports do núcleo funcionam sem SDKs instalados; testes dos DTOs, configuração e registry passam.

### Fase 2 — Capacidades locais e análise
- Implementar primeiro o léxico crítico e sua normalização, depois a extração acústica e as regras vocais.
- Implementar o adaptador local de análise textual e, em seguida, a integração com eventos de áudio.
- Tratar arquivos curtos, áudio ruidoso, dependências locais ausentes e evidências insuficientes sem falhas silenciosas.
- Validar que termos críticos são detectados mesmo quando NLP ou nuvem estão desativados.

**Passos relacionados:** 6 (provedores locais), 7 e 8.

**Critério de saída:** testes locais determinísticos cobrem sinais normais e sintéticos, variações de termos e baixa qualidade de áudio.

### Fase 3 — Detector e fluxo sem nuvem
- Implementar o `AudioDetector` por injeção das portas, começando pelo fluxo acústico e léxico local.
- Adicionar o limite mínimo de duração, a opção de desativar nuvem e os registros explícitos de privacidade.
- Testar integração com provedores fake e confirmar que o caminho local não instancia SDKs nem tenta acessar a rede.

**Passos relacionados:** 9 e 15.

**Critério de saída:** caminho local completo produz eventos e não chama transcrição ou NLP remoto.

### Fase 4 — Adaptadores de provedores
- Implementar AWS Transcribe e Comprehend usando dependências opcionais, timeout, tratamento explícito de falhas e mocks nos testes.
- Cobrir o parser de saída do Transcribe com fixture local e validar a restrição de uso dos serviços médicos ao inglês suportado.
- Implementar os adaptadores Azure e Whisper mantendo os mesmos contratos e mensagens claras quando suas dependências não estiverem instaladas.
- Verificar idiomas, limites de payload, consolidação de blocos e ausência de chamadas reais à nuvem nos testes.

**Passos relacionados:** 4, 5 e 6.

**Critério de saída:** cada adaptador pode ser construído pelo registry e testado isoladamente sem rede; erros de provedor são convertidos em exceções próprias.

### Fase 5 — Pipeline, CLI e relatórios
- Orquestrar carregamento, análise, eventos, alertas e relatório sem duplicar o motor de alertas existente.
- Criar o ponto de entrada e flags solicitadas, conectando `--no-cloud` ao caminho local.
- Produzir todas as saídas previstas, aplicar rótulos legíveis e registrar provedor, destino do áudio e limiares no relatório.
- Garantir que diretórios de resultados e arquivos com dados não sejam versionados.

**Passos relacionados:** 11 e 12; integração final do passo 10.

**Critério de saída:** execução local de ponta a ponta funciona sem credenciais e gera o conjunto de saídas definido.

### Fase 6 — Regressão, documentação e aceite
- Completar os testes unitários e de integração do passo 13, sempre com dados locais, áudio sintético ou provedores fake.
- Executar a suíte completa e comparar os resultados das Etapas 1 e 3 com a linha de base.
- Atualizar o README e criar a documentação de arquitetura, incluindo limitações de idioma, privacidade e custos.
- Fazer uma verificação final dos critérios de aceite em modo local e, para a AWS, por testes mockados e configuração documentada — sem exigir credenciais ou tráfego real em CI.

**Passos relacionados:** 13 e 14.

**Critério de saída:** todos os testes passam; os critérios de aceite local estão demonstrados; as instruções de execução e as limitações dos provedores estão documentadas.

### Dependências e riscos a acompanhar
- Os passos 1, 2 e 10 são pré-requisitos para os adaptadores e o detector; definir as portas antes de integrar qualquer SDK.
- A análise acústica e seus limiares exigem validação com dados representativos. As heurísticas devem ser apresentadas como sinais de triagem, não como diagnóstico médico.
- Serviços médicos da AWS não suportam pt-BR; a configuração deve impedir seu uso para esse idioma e explicar claramente a alternativa padrão.
- A execução local deve ser validada antes da integração AWS/Azure para detectar dependências acidentais de rede ou nuvem.
- Custos, retenção e privacidade devem ser verificados antes de qualquer teste manual com áudio real; testes automatizados nunca enviam dados.

## PASSO 1 — Modelo de domínio
Em src/medmonitor/core/models.py:
- adicionar AUDIO ao enum Modality;
- criar os tipos de evento de áudio em um Enum/constantes de string: CANSAÇO_VOCAL, DESCONFORTO_RESPIRATÓRIO, TERMO_CRITICO, SENTIMENTO_NEGATIVO, QUALIDADE_AUDIO_BAIXA;
- garantir que AnomalyEvent aceite modality=AUDIO, tipo, severidade, timestamp e evidência (dict com o trecho de transcrição, feature acústica ou termo encontrado).

## PASSO 2 — Portas (contratos)
Criar src/medmonitor/audio/ports.py com Protocol + dataclasses:

    @dataclass(frozen=True)
    class TranscriptSegment: start: float; end: float; text: str; confidence: float | None = None

    @dataclass(frozen=True)
    class Transcript: text: str; language: str; duration_s: float; segments: tuple[TranscriptSegment, ...] = (); provider: str = ""

    @dataclass(frozen=True)
    class TextInsights: language: str; sentiment: str; sentiment_scores: dict[str, float] = {}; key_phrases: tuple[str, ...] = (); entities: tuple[dict, ...] = (); provider: str = ""

    class SpeechToText(Protocol):
        name: str
        def transcribe(self, audio_path: str, language: str = "pt-BR") -> Transcript: ...

    class TextAnalytics(Protocol):
        name: str
        def analyze(self, text: str, language: str = "pt") -> TextInsights: ...

    class AcousticAnalyzer(Protocol):
        name: str
        def analyze(self, audio_path: str) -> dict: ...

Nenhum SDK nessas assinaturas. Exceções próprias em audio/errors.py: AudioProviderError, UnsupportedLanguageError.

## PASSO 3 — Fábrica de provedores
Criar src/medmonitor/audio/registry.py com dois dicionários nome -> (módulo, classe) e funções build_speech_to_text(name, settings) e build_text_analytics(name, settings), usando importlib.import_module para import tardio.
Mapas:
- speech: aws -> aws_transcribe.AwsTranscribe; azure -> azure_speech.AzureSpeech; whisper -> local_whisper.WhisperLocal
- nlp: aws -> aws_comprehend.AwsComprehend; azure -> azure_language.AzureLanguage; local -> local_lexicon.LocalLexicon
Nome inválido deve levantar ValueError listando as opções válidas.

## PASSO 4 — Adaptador AWS de transcrição
Criar src/medmonitor/audio/providers/aws_transcribe.py:
- upload do arquivo para S3 (bucket e região em settings);
- start_transcription_job (padrão, pt-BR) ou start_medical_transcription_job quando settings.use_medical e o idioma for en-US;
- polling com backoff até COMPLETED/FAILED e timeout configurável;
- ler o JSON de saída no S3 e montar Transcript com segments a partir dos itens type == "pronunciation";
- aceitar custom vocabulary (settings.vocabulary_name) no start_transcription_job;
- traduzir falhas do boto3 para AudioProviderError.
Seguir esta referência de implementação:

    class AwsTranscribe:
        name = "aws-transcribe"
        def __init__(self, settings): ...  # boto3.client("s3"), boto3.client("transcribe")
        def transcribe(self, audio_path, language="pt-BR") -> Transcript: ...

## PASSO 5 — Adaptador AWS de NLP
Criar src/medmonitor/audio/providers/aws_comprehend.py:
- detect_sentiment e detect_key_phrases com language_code derivado do idioma (pt/en/es);
- detect_entities (Comprehend Medical) apenas quando settings.use_medical e idioma == en; caso contrário, pular e registrar no log;
- montar TextInsights com sentiment_scores completo;
- se o texto exceder o limite de 5.000 bytes por chamada, dividir em blocos e consolidar o sentimento por média ponderada.

## PASSO 6 — Adaptadores alternativos
Criar, com o mesmo contrato:
- providers/azure_speech.py e providers/azure_language.py (implementação equivalente ao enunciado original, mantida como opção);
- providers/local_whisper.py usando faster-whisper, modelo configurável e device cpu;
- providers/local_lexicon.py que faz análise local de termos críticos e sentimento por léxico pt-BR, sem rede.
Todos devem degradar com mensagem clara se a dependência não estiver instalada.

## PASSO 7 — Análise acústica local
Criar src/medmonitor/audio/acoustic.py:
- carregar o áudio (librosa ou soundfile, 16 kHz mono);
- extrair por janela: energia RMS, taxa de fala (speech rate), duração e frequência de pausas, razão pausa/fala, f0 médio e desvio, jitter, shimmer, HNR, intensidade relativa;
- retornar dict com features agregadas e duração total de fala;
- tolerar áudio curto ou ruidoso retornando qualidade baixa em vez de exceção.
Criar src/medmonitor/audio/vocal_rules.py com heurísticas documentadas e limiares vindos de settings:
- cansaço: energia média baixa + f0 instável + pausas longas frequentes + taxa de fala reduzida;
- desconforto respiratório: pausas curtas e muito frequentes, fala entrecortada, shimmer elevado, energia irregular.
Cada regra retorna lista de eventos candidatos com severidade e a evidência numérica que a disparou.

## PASSO 8 — Termos críticos locais
Criar src/medmonitor/audio/terms.py:
- léxico pt-BR de termos críticos agrupado por gravidade (ex.: falta de ar, dor no peito, sangramento, tontura, piora, febre alta, não consigo respirar), incluindo variações e sinônimos;
- normalização sem acento e case-insensitive;
- função que retorna os termos encontrados com posição no texto e severidade sugerida;
- esse léxico roda SEMPRE, mesmo sem nuvem, e complementa o key phrases do provedor.

## PASSO 9 — Detector e eventos
Criar src/medmonitor/audio/events.py convertendo saídas de acústica, léxico e NLP em AnomalyEvent(modality=AUDIO).
Criar src/medmonitor/detectors/audio_detector.py implementando AnomalyDetector, recebendo stt, nlp, acoustic e settings por injeção no construtor. Fluxo:
1. análise acústica local -> eventos vocais;
2. se settings.cloud_enabled e a duração de fala >= settings.min_cloud_seconds: transcrever, rodar léxico local sobre a transcrição, e se settings.use_nlp rodar o provedor de NLP;
3. consolidar, ordenar por severidade e devolver a lista.
Mapeamento de severidade: termo crítico de gravidade alta -> CRÍTICA; desconforto respiratório -> ALTA; cansaço vocal -> MÉDIA; sentimento negativo isolado ou qualidade baixa -> BAIXA (não vira alerta).

## PASSO 10 — Configuração
Em config/settings.py adicionar um bloco audio (dataclass) com:
speech_provider, nlp_provider, region, bucket, language="pt-BR", use_medical=False, use_nlp=True, cloud_enabled=True, min_cloud_seconds=30, vocabulary_name=None, whisper_model="small", timeout_s, e os limiares numéricos das regras vocais.
Criar .env.example com todas as variáveis, incluindo AUDIO_PROVIDER_SPEECH, AUDIO_PROVIDER_NLP, AUDIO_REGION, AUDIO_BUCKET, AUDIO_LANGUAGE, AUDIO_MIN_CLOUD_SECONDS. Chaves e região nunca versionadas: usar .env ignorado pelo git, como já ocorre no projeto.

## PASSO 11 — Pipeline e ponto de entrada
Criar pipelines/audio_pipeline.py orquestrando as mesmas etapas dos pipelines existentes (carregar -> analisar -> eventos -> alertas -> relatório).
Criar pipeline_etapa2.py na raiz, espelhando o padrão de pipeline_etapa1.py, com as flags:
--audio ARQUIVO, --provider-speech, --provider-nlp, --no-cloud, --language, --output-dir, --data-dir, --replay-delay.
Saídas em outputs/etapa2/: relatorio_etapa2.md, transcricao.json, eventos_voz.csv, alerts.jsonl, summary.json, features_acusticas.json. Tudo ignorado pelo git, como nas demais etapas.

## PASSO 12 — Relatório e rótulos
Adicionar rótulos legíveis dos novos tipos de evento em reporting/labels.py.
O relatório da Etapa 2 deve conter: arquivo e duração analisados, provedor real usado, features acústicas com os limiares aplicados, transcrição com falantes/segmentos, termos críticos encontrados com posição, sentimento com scores, alertas gerados com destinatários, e uma seção explícita de privacidade informando se o áudio saiu ou não da máquina e para qual provedor.

## PASSO 13 — Testes (sem rede)
Criar tests/test_audio_*.py cobrindo:
- regras vocais com features sintéticas (cansaço, respiração, normal);
- léxico de termos com variações de acento e caixa;
- conversão de eventos e mapeamento de severidade;
- integração do AudioDetector com provedores fake implementando as portas;
- registry com nome válido e inválido;
- parser do JSON do Transcribe a partir de um fixture local;
- pipeline completo com stt/nlp fake e áudio sintético gerado em temp_dir.
Manter todos os 69 testes existentes passando.

## PASSO 14 — Documentação
Atualizar README.md: marcar Etapa 2 como concluída, documentar flags, saídas, provedores e a limitação de idioma dos serviços médicos.
Criar docs/audio_arquitetura.md com o diagrama do fluxo (áudio -> acústica local -> transcrição -> léxico/NLP -> eventos -> motor de alertas) e a tabela de equivalência Azure -> AWS.
Explicar no documento que trocar de nuvem é uma variável de ambiente.

## PASSO 15 — Guarda de custo e privacidade
Implementar em config/settings.py e no detector:
- só enviar áudio à nuvem acima de min_cloud_seconds;
- log explícito por arquivo informando "áudio enviado para <provedor>" ou "processamento 100% local";
- opção --no-cloud que força acoustic + local_lexicon.

## CRITÉRIOS DE ACEITE
- python pipeline_etapa2.py roda em modo 100% local sem nenhuma credencial e produz todas as saídas.
- Com AUDIO_PROVIDER_SPEECH=aws e AUDIO_PROVIDER_NLP=aws, roda na AWS sem alterar nenhum arquivo de detectors/ ou pipelines/.
- Trocar para azure ou whisper/local não exige mudança de código.
- pytest passa integralmente, sem chamadas de rede.
- Etapas 1 e 3 seguem inalteradas em comportamento.

## TÓPICO FINAL OBRIGATÓRIO NO README — ALTERNATIVAS GRATUITAS
Incluir uma seção "Alternativas gratuitas de nuvem e execução local" com:
- Google Cloud: Speech-to-Text e Natural Language com franquia mensal gratuita, bom suporte a pt-BR.
- Microsoft Azure: Speech (plano F0) e Text Analytics com franquia mensal; é o provedor do enunciado original.
- AWS Free Tier: Transcribe 60 min/mês e Comprehend 50 mil unidades/mês por 12 meses.
- IBM Watson: planos Lite de Speech to Text e Natural Language Understanding com limite mensal baixo.
- Hugging Face Inference API: crédito gratuito mensal para Whisper e modelos de NLP.
- Local e sem custo: faster-whisper, Whisper.cpp, Vosk, spaCy com léxico próprio e Ollama — melhor opção quando houver dados de paciente.
Adicionar uma nota de que os limites mudam com frequência e devem ser conferidos nas páginas de preço antes de fixar números no relatório.

## FORMATO DA ENTREGA
Entregue o código em arquivos completos e prontos para colar, na ordem dos passos, com um resumo final do que foi criado e de como rodar em modo local e em modo AWS.

## REGISTRO DA EXECUÇÃO

| Fase | Commit | Resultado e validação |
|---|---|---|
| 0 — Preparação e linha de base | `4a297c4` | Plano registrado; suíte original: 69 testes passando. |
| 1 — Contratos, domínio e configuração | `948c3b6` | DTOs, portas, erros, registry e configuração; 73 testes passando. |
| 2 — Capacidades locais e análise | `9a31e7a` | Acústica, termos, regras vocais e léxico local; 77 testes passando. |
| 3 — Detector e fluxo sem nuvem | `3417618` | Eventos, detector, guardas de custo/privacidade e testes fake; 81 testes passando. |
| 4 — Adaptadores de provedores | `0a536a1` | AWS, Azure e Whisper lazy; adapters testados sem rede; 91 testes passando. |
| 5 — Pipeline, CLI e relatórios | `bbe62a9` | CLI, pipeline, seis artefatos e execução local sintética; 95 testes passando. |
| 6 — Regressão, documentação e aceite | Este commit | README, arquitetura e registro final; suíte completa: 95 testes; AWS/Azure sem chamadas reais. |

O teste de aceitação local executou `pipeline_etapa2.py` com WAV sintético e `--no-cloud`, sem credenciais, e verificou
a criação de `relatorio_etapa2.md`, `transcricao.json`, `eventos_voz.csv`, `alerts.jsonl`, `summary.json` e
`features_acusticas.json`.