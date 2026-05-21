import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from openai import OpenAI
load_dotenv()

openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
)

class ImageSummaryInput(BaseModel):
    image_b64: str = Field(..., description="Base64 encoded image string")
    media_type: str = Field(default="png", description="Image media type e.g. png, jpg")

class ImageSummaryOutput(BaseModel):
    summary: str = Field(...,description="Detailed, retrieval-optimized image description")

@tool("summarize_image_chunk",args_schema=ImageSummaryInput,)
def summarize_image_chunk(image_b64: str, media_type: str = "png") -> dict:

    """
    Summarizes an image into a detailed, retrieval-optimized textual description.
    Accepts base64 encoded image.
    The output is used for embedding and retrieval in RAG pipelines.
    """

    PROMPT = """You are an assistant tasked with summarizing images for retrieval.
These images may contain photographs, diagrams, graphs, charts, tables, or text pages. Your summaries will be embedded and used to retrieve the raw image for question answering.

Provide a detailed, retrieval-optimized description capturing all relevant visual and textual content. Include any visible headings, key phrases, chart types, axis labels, data trends, table structures, and notable visual features.

If the image contains only a company logo, respond with exactly:
Company logo

For all other images, do not add words like “Summary” or “This image represents” at the start.

"""
    data_url = f"data:image/{media_type};base64,{image_b64}"

    response = openai_client.chat.completions.create(
        model=os.getenv("OPENAI_VISION_MODEL"),
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url
                        }
                    }
                ]
            }
        ],
    )

    return ImageSummaryOutput(
        summary=response.choices[0].message.content.strip()
    ).model_dump()

