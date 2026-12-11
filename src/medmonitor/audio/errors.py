"""Exceções do subsistema de áudio."""


class AudioProviderError(RuntimeError):
    """Falha ao usar um provedor de áudio ou análise textual."""


class UnsupportedLanguageError(AudioProviderError):
    """Idioma não suportado pelo provedor selecionado."""
