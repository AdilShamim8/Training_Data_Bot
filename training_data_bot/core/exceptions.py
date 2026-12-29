class TrainingDataBotError(Exception):
    pass

class ConfigurationError(TrainingDataBotError):
    pass

class DocumentLoadError(TrainingDataBotError):
    def __init__(self, message, file_path=None, cause=None):
        super().__init__(message)
        self.file_path = file_path
        self.cause = cause


class UnsupportedTaskTypeError(TrainingDataBotError):
    """Raised when a task type is requested that has no implementation.

    The previous behavior emitted training examples whose output was the literal
    string "Not implemented task type" (GAP-004); refusing loudly is the correct
    contract for data that will be trained on.
    """

    def __init__(self, task_type, message=None):
        self.task_type = task_type
        super().__init__(
            message
            or f"Task type '{getattr(task_type, 'value', task_type)}' is declared but not implemented. "
            "Remove it from the request or use one of the implemented types "
            "(qa_generation, classification, summarization)."
        )