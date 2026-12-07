"""Demo interativa (Gradio) do modelo campeão, publicada no Hugging Face Spaces.

Roda o mesmo ``PurchasePredictor`` da API sobre o modelo exportado em ``models/champion``.
Localmente: ``PYTHONPATH=src python space/app.py`` (com o modelo já baixado pelo ``dvc pull``).
No Space, ``scripts/deploy_hf_space.py`` copia este arquivo, o pacote e o modelo para a raiz.
"""

import os
from pathlib import Path
from typing import Any

import gradio as gr
from pydantic import ValidationError

from purchase_propensity.api.predictor import PurchasePredictor
from purchase_propensity.api.schemas import SESSION_EXAMPLE, Session

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/champion"))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
REPO_URL = "https://github.com/joao-victor-galvao/propensao-compra-mlops"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]

# Ordem dos campos = ordem dos componentes de entrada e das colunas dos exemplos.
FIELDS = list(Session.model_fields)
START: dict[str, Any] = dict(SESSION_EXAMPLE)

LOW_INTENT_EXAMPLE: dict[str, Any] = {
    **SESSION_EXAMPLE,
    "Administrative": 0,
    "Administrative_Duration": 0.0,
    "ProductRelated": 3,
    "ProductRelated_Duration": 45.0,
    "BounceRates": 0.15,
    "ExitRates": 0.18,
    "PageValues": 0.0,
    "Month": "May",
    "VisitorType": "New_Visitor",
}

DESCRIPTION = f"""
# 🛒 Purchase propensity

Will this e-commerce session end in a purchase? Describe the browsing behaviour and the
**champion model** (HistGradientBoosting, test PR-AUC 0.74 vs. 0.16 random baseline) returns
the probability. It is the same model the FastAPI service serves, promoted through the MLflow
Model Registry by a DVC pipeline.

Code, pipeline and experiments: [{REPO_URL.removeprefix("https://")}]({REPO_URL})
"""

FOOTNOTE = """
Data: [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468)
(UCI, 12,330 sessions, 15.6% purchases). `PageValues` is the strongest signal: the average value
of the pages visited before a transaction. Codes such as browser or region are anonymised
categories from the original dataset.
"""

_predictor = PurchasePredictor.from_path(MODEL_PATH, THRESHOLD)


def predict(*values: Any) -> tuple[dict[str, float], str]:  # noqa: ANN401
    """Valida a sessão com o mesmo schema da API e devolve probabilidade e decisão."""
    try:
        session = Session(**dict(zip(FIELDS, values, strict=True)))
    except ValidationError as error:
        fields = ", ".join(str(issue["loc"][0]) for issue in error.errors())
        raise gr.Error(f"Check these inputs: {fields}") from error
    prediction = _predictor.predict([session])[0]
    probability = prediction.purchase_probability
    verdict = "likely to buy" if prediction.will_purchase else "unlikely to buy"
    summary = (
        f"**{probability:.1%}** purchase probability: {verdict} "
        f"(decision threshold {prediction.threshold:.2f}, model "
        f"`{_predictor.model_name}` v{_predictor.model_version})."
    )
    return {"Purchase": probability, "No purchase": 1 - probability}, summary


def _count(label: str, field: str) -> gr.Number:
    minimum = Session.model_fields[field].metadata[0].ge
    return gr.Number(label=label, value=START[field], precision=0, minimum=minimum)


def _amount(label: str, field: str) -> gr.Number:
    return gr.Number(label=label, value=START[field], minimum=0)


def _rate(label: str, field: str, maximum: float, step: float) -> gr.Slider:
    return gr.Slider(0, maximum, value=START[field], step=step, label=label)


def _inputs() -> list[gr.components.Component]:
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Pages visited and seconds spent**")
            pages = [
                _count("Administrative pages", "Administrative"),
                _amount("Administrative seconds", "Administrative_Duration"),
                _count("Informational pages", "Informational"),
                _amount("Informational seconds", "Informational_Duration"),
                _count("Product pages", "ProductRelated"),
                _amount("Product seconds", "ProductRelated_Duration"),
            ]
        with gr.Column():
            gr.Markdown("**Engagement**")
            engagement = [
                _rate("Bounce rate", "BounceRates", maximum=0.2, step=0.001),
                _rate("Exit rate", "ExitRates", maximum=0.2, step=0.001),
                _amount("Page value", "PageValues"),
                _rate("Special day proximity", "SpecialDay", maximum=1, step=0.2),
            ]
        with gr.Column():
            gr.Markdown("**Context**")
            month = gr.Dropdown(MONTHS, value=START["Month"], label="Month")
            codes = [
                _count("Operating system (code)", "OperatingSystems"),
                _count("Browser (code)", "Browser"),
                _count("Region (code)", "Region"),
                _count("Traffic type (code)", "TrafficType"),
            ]
            visitor = gr.Dropdown(VISITOR_TYPES, value=START["VisitorType"], label="Visitor type")
            weekend = gr.Checkbox(value=START["Weekend"], label="Weekend")
    return [*pages, *engagement, month, *codes, visitor, weekend]


def build_demo() -> gr.Blocks:
    """Monta a interface: entradas da sessão, exemplos e resultado."""
    with gr.Blocks(title="Purchase propensity") as demo:
        gr.Markdown(DESCRIPTION)
        inputs = _inputs()
        button = gr.Button("Predict", variant="primary")
        with gr.Row():
            label = gr.Label(label="Probability", num_top_classes=2)
            summary = gr.Markdown()
        button.click(predict, inputs=inputs, outputs=[label, summary], api_name="predict")
        gr.Examples(
            examples=[
                [SESSION_EXAMPLE[field] for field in FIELDS],
                [LOW_INTENT_EXAMPLE[field] for field in FIELDS],
            ],
            example_labels=["High-intent returning visitor", "Quick bounce from a new visitor"],
            inputs=inputs,
            outputs=[label, summary],
            fn=predict,
            run_on_click=True,
            api_visibility="private",
        )
        gr.Markdown(FOOTNOTE)
        demo.load(predict, inputs=inputs, outputs=[label, summary], api_visibility="private")
    return demo


if __name__ == "__main__":
    build_demo().launch()
