"""Adaptador AWS Transcribe; boto3 só é importado ao construir o provedor."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from medmonitor.audio.errors import AudioProviderError, UnsupportedLanguageError
from medmonitor.audio.ports import Transcript, TranscriptSegment
from medmonitor.config.settings import AudioConfig

_MEDICAL_LANGUAGES = {"en-US", "es-US"}
_FORMATS = {"wav": "wav", "mp3": "mp3", "flac": "flac", "ogg": "ogg", "amr": "amr",
            "webm": "webm", "m4a": "mp4", "mp4": "mp4"}


class AwsTranscribe:
    name = "aws-transcribe"

    def __init__(self, settings: AudioConfig, *, s3_client=None, transcribe_client=None):
        self.settings = settings
        self._error_types: tuple[type[BaseException], ...] = ()
        if s3_client is None or transcribe_client is None:
            try:
                import boto3
                from botocore.exceptions import BotoCoreError, ClientError
            except ImportError as exc:
                raise AudioProviderError(
                    "AWS Transcribe requer a dependência opcional: pip install '.[aws]'."
                ) from exc
            self._error_types = (BotoCoreError, ClientError)
            s3_client = s3_client or boto3.client("s3", region_name=settings.region)
            transcribe_client = transcribe_client or boto3.client(
                "transcribe", region_name=settings.region
            )
        self.s3 = s3_client
        self.transcribe_client = transcribe_client

    def transcribe(self, audio_path: str, language: str = "pt-BR") -> Transcript:
        if not self.settings.bucket:
            raise AudioProviderError("Configure AUDIO_BUCKET para usar AWS Transcribe.")
        if self.settings.use_medical and language not in _MEDICAL_LANGUAGES:
            raise UnsupportedLanguageError(
                "Transcribe Medical aceita en-US/es-US; use Transcribe padrão para este idioma."
            )
        extension = Path(audio_path).suffix.lower().lstrip(".")
        media_format = _FORMATS.get(extension)
        if not media_format:
            raise AudioProviderError(f"Formato de áudio não suportado pelo Transcribe: {extension!r}.")

        job_id = uuid.uuid4().hex
        job_name = f"medmonitor-{job_id}"
        input_key = f"medmonitor/input/{job_id}.{extension}"
        output_key = f"medmonitor/output/{job_id}.json"
        try:
            self.s3.upload_file(audio_path, self.settings.bucket, input_key)
            media = {"MediaFileUri": f"s3://{self.settings.bucket}/{input_key}"}
            if self.settings.use_medical:
                self.transcribe_client.start_medical_transcription_job(
                    MedicalTranscriptionJobName=job_name,
                    LanguageCode=language,
                    MediaFormat=media_format,
                    Media=media,
                    OutputBucketName=self.settings.bucket,
                    OutputKey=output_key,
                    Specialty="PRIMARYCARE",
                    Type="CONVERSATION",
                )
                job_key = "MedicalTranscriptionJob"
                job_name_key = "MedicalTranscriptionJobName"
            else:
                request = {
                    "TranscriptionJobName": job_name,
                    "LanguageCode": language,
                    "MediaFormat": media_format,
                    "Media": media,
                    "OutputBucketName": self.settings.bucket,
                    "OutputKey": output_key,
                }
                if self.settings.vocabulary_name:
                    request["Settings"] = {"VocabularyName": self.settings.vocabulary_name}
                self.transcribe_client.start_transcription_job(**request)
                job_key = "TranscriptionJob"
                job_name_key = "TranscriptionJobName"
            self._wait_for_completion(job_name, job_key, job_name_key)
            response = self.s3.get_object(Bucket=self.settings.bucket, Key=output_key)
            payload = json.loads(response["Body"].read().decode("utf-8"))
            return parse_transcribe_output(payload, language)
        except self._error_types as exc:
            raise AudioProviderError(f"Falha no AWS Transcribe/S3: {exc}") from exc

    def _wait_for_completion(self, job_name: str, job_key: str, name_key: str) -> None:
        deadline = time.monotonic() + self.settings.timeout_s
        delay = max(0.1, self.settings.poll_interval_s)
        while True:
            response = self.transcribe_client.get_transcription_job(**{name_key: job_name})
            job = response[job_key]
            status = job["TranscriptionJobStatus"]
            if status == "COMPLETED":
                return
            if status == "FAILED":
                raise AudioProviderError(
                    f"Transcrição AWS falhou: {job.get('FailureReason', 'motivo não informado')}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AudioProviderError(
                    f"Timeout aguardando AWS Transcribe ({self.settings.timeout_s:.0f} s)."
                )
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 10.0)


def parse_transcribe_output(payload: dict[str, Any], language: str = "pt-BR") -> Transcript:
    results = payload.get("results", {})
    transcripts = results.get("transcripts", [])
    if not transcripts or not transcripts[0].get("transcript"):
        raise AudioProviderError("A resposta do Transcribe não contém uma transcrição.")
    segments: list[TranscriptSegment] = []
    for item in results.get("items", []):
        if item.get("type") != "pronunciation":
            continue
        alternatives = item.get("alternatives", [])
        if not alternatives:
            continue
        start = float(item.get("start_time", 0.0))
        end = float(item.get("end_time", start))
        confidence = alternatives[0].get("confidence")
        segments.append(
            TranscriptSegment(
                start=start,
                end=end,
                text=str(alternatives[0].get("content", "")),
                confidence=float(confidence) if confidence is not None else None,
            )
        )
    duration = float(payload.get("audio", {}).get("duration", 0.0))
    if not duration:
        duration = max((segment.end for segment in segments), default=0.0)
    return Transcript(
        text=transcripts[0]["transcript"],
        language=payload.get("language_code", language),
        duration_s=duration,
        segments=tuple(segments),
        provider="aws-transcribe",
    )
