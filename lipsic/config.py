from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    LIPSIC_DATA_DIR: Path = Path("./data")
    LIPSIC_DATABASE_PATH: Path = Path("./data/lipsic.sqlite3")
    LIPSIC_ENGINE_BACKEND: str = "command"
    LIPSIC_ENGINE_COMMAND: str = ""
    LIPSIC_MUSETALK_ROOT: str = ""
    LIPSIC_MUSETALK_PYTHON: str = "python"
    LIPSIC_MUSETALK_INFERENCE_CONFIG: str = "configs/inference/test.yaml"
    LIPSIC_MUSETALK_TIMEOUT_SECONDS: int = 21600
    LIPSIC_MUSETALK_BATCH_SIZE: int = 1
    LIPSIC_MUSETALK_FLOAT16: bool = True
    LIPSIC_HALLO2_ROOT: str = ""
    LIPSIC_HALLO2_CONFIG: str = "configs/inference/long.yaml"
    LIPSIC_HALLO2_PYTHON: str = "python"
    LIPSIC_HALLO2_TIMEOUT_SECONDS: int = 21600
    LIPSIC_GPU_WORKER_URL: str = ""
    LIPSIC_GPU_WORKER_TOKEN: str = ""
    LIPSIC_GPU_WORKER_TIMEOUT_SECONDS: int = 21600
    LIPSIC_STUDIO_BACKGROUND: str = ""
    LIPSIC_OUTPUT_WIDTH: int = 1280
    LIPSIC_OUTPUT_HEIGHT: int = 720
    LIPSIC_FPS: int = 25
    LIPSIC_MAX_UPLOAD_MB: int = 250
    LIPSIC_WORKER_CONCURRENCY: int = 1

    @property
    def jobs_dir(self) -> Path:
        return self.LIPSIC_DATA_DIR / "jobs"

    @property
    def characters_dir(self) -> Path:
        return self.LIPSIC_DATA_DIR / "characters"


settings = Settings()
