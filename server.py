"""AI Endpoints for self hosted excalidraw (https://github.com/excalidraw/excalidraw)
Make sure to update VITE_APP_AI_BACKEND env variable to this server before starting excalidraw
1. /v1/ai/text-to-diagram/generate
2. /v1/ai/diagram-to-code/generate
"""

import logging
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from litellm import completion
from pydantic import BaseModel

load_dotenv(override=True)

loglevel = (
    logging.INFO if os.environ.get("LOG_LEVEL", "INFO") == "INFO" else logging.DEBUG
)

logging.basicConfig(
    level=loglevel,
    format="%(filename)s - %(asctime)s [%(levelname)s] - %(message)s",
)

logger = logging.getLogger(__name__)
app = FastAPI()


def get_reasoning_effort_literal(
    s: str | None,
) -> Literal["none", "minimal", "low", "medium", "high", "default"]:
    if s:
        s = s.lower().strip()
        if s in ["none", "minimal", "low", "medium", "high", "default"]:
            return s  # type: ignore
    return "none"


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],  # Allows all headers
)


class TextToDiagramRequest(BaseModel):
    prompt: str


class TextToDiagramResponse(BaseModel):
    generatedResponse: str  # Mermaid Output


@app.post("/v1/ai/text-to-diagram/generate")
async def text_to_diagram(req: TextToDiagramRequest) -> TextToDiagramResponse:
    logger.debug(f"text_to_diagram: Got request: {req}")
    load_dotenv(override=True)
    system_prompt_file = os.environ.get(
        "TEXT_TO_DIAGRAM_SYSTEM_PROMPT_FILE",
        "./prompts/text_to_diagram_system_prompt.txt",
    )
    logger.debug(f"Loading prompt file: {system_prompt_file}")
    system_prompt = Path(system_prompt_file).read_text()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": req.prompt},
    ]
    response = completion(
        model=os.environ.get("TEXT_TO_DIAGRAM_MODEL", "ollama/gpt-oss:20b"),
        messages=messages,
        reasoning_effort=get_reasoning_effort_literal(
            os.environ.get("TEXT_TO_DIAGRAM_MODEL_REASONING_EFFORT")
        ),
    )
    mermaid_text: str = response.choices[0].message.content  # type: ignore
    if "```mermaid" in mermaid_text:
        mermaid_text = mermaid_text.replace("```mermaid", "").replace("```", "")
    return TextToDiagramResponse(generatedResponse=mermaid_text)


class DiagramToCodeRequest(BaseModel):
    image: str
    texts: str
    theme: str


class DiagramToCodeResponse(BaseModel):
    html: str  # HTML/SVG Code of the Image


@app.post("/v1/ai/diagram-to-code/generate")
async def diagram_to_code(req: DiagramToCodeRequest) -> DiagramToCodeResponse:
    logger.debug(f"diagram_to_code: Got request: {req}")
    load_dotenv(override=True)
    system_prompt_file = os.environ.get(
        "DIAGRAM_TO_CODE_SYSTEM_PROMPT_FILE",
        "./prompts/diagram_to_code_system_prompt.txt",
    )
    logger.debug(f"Loading prompt file: {system_prompt_file}")
    system_prompt = Path(system_prompt_file).read_text()
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"theme: {req.theme}\ntexts: {req.texts}",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": req.image},
                },
            ],
        },
    ]
    response = completion(
        model=os.environ.get("DIAGRAM_TO_CODE_MODEL", "ollama/qwen2.5vl:3b"),
        messages=messages,
        reasoning_effort=get_reasoning_effort_literal(
            os.environ.get("DIAGRAM_TO_CODE_MODEL_REASONING_EFFORT")
        ),
    )
    html: str = response.choices[0].message.content  # type: ignore
    if "```html" in html:
        html = html.replace("```html", "").replace("```", "")
    return DiagramToCodeResponse(html=html)
