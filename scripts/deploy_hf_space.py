"""Publica a demo Gradio do modelo campeão no Hugging Face Spaces (plano gratuito).

Uso:
    poetry run python scripts/deploy_hf_space.py

Requer HF_USER e HF_TOKEN (permissão Write) no .env e o modelo em models/champion
(gerado por `dvc repro` ou baixado com `dvc pull`). O Space recebe só o necessário para a
inferência: `space/app.py`, `space/requirements.txt`, o pacote `purchase_propensity` e o
modelo exportado. Spaces com SDK Gradio rodam de graça em CPU básica.
"""

import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from pydantic_settings import BaseSettings, SettingsConfigDict

SPACE_NAME = "purchase-propensity"
GRADIO_VERSION = "6.33.0"
SPACE_FILES = {
    "space/app.py": "app.py",
    "space/requirements.txt": "requirements.txt",
}
SPACE_DIRS = {
    "src/purchase_propensity": "purchase_propensity",
    "models/champion": "models/champion",
}
SPACE_CARD = f"""---
title: Purchase Propensity
emoji: 🛒
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: {GRADIO_VERSION}
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Will this e-commerce session end in a purchase?
---

# Purchase propensity

Interactive demo of the champion model (HistGradientBoosting, test PR-AUC 0.74) from an
end-to-end MLOps project: DVC pipeline, MLflow tracking and Model Registry, FastAPI service
and CI.

Code, pipeline and experiments: https://github.com/joao-victor-galvao/propensao-compra-mlops
"""


class DeploySettings(BaseSettings):
    """Credenciais do Hugging Face lidas do .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    hf_user: str
    hf_token: str


def stage_space_files(destination: Path) -> None:
    """Copia para ``destination`` só o necessário para a demo rodar no Space."""
    for source, target in SPACE_FILES.items():
        shutil.copy2(source, destination / target)
    for source, target in SPACE_DIRS.items():
        shutil.copytree(source, destination / target, ignore=shutil.ignore_patterns("__pycache__"))
    (destination / "README.md").write_text(SPACE_CARD, encoding="utf-8")


def main() -> None:
    """Cria o Space (se não existir) e envia os arquivos; o HF instala e sobe a demo."""
    if not Path("models/champion/MLmodel").exists():
        raise SystemExit("models/champion não encontrado: rode `dvc repro` ou `dvc pull` antes.")
    settings = DeploySettings()  # type: ignore[call-arg]
    api = HfApi(token=settings.hf_token)
    repo_id = f"{settings.hf_user}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    with tempfile.TemporaryDirectory() as staging:
        stage_space_files(Path(staging))
        api.upload_folder(
            folder_path=staging,
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy da demo de propensão de compra",
        )
    print(f"Space publicado: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
