"""Demo support-assistant used to showcase Snyk AIBOM generation."""
from anthropic import Anthropic
from datasets import load_dataset
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

# --- Datasets ---
reviews = load_dataset("imdb", split="train[:100]")
qa_data = load_dataset("squad", split="validation[:50]")

# --- Open-source models (Hugging Face) ---
sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
classifier = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# --- Hosted models ---
openai_client = OpenAI()
anthropic_client = Anthropic()


def ask_gpt(prompt: str) -> str:
    r = openai_client.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content


def ask_claude(prompt: str) -> str:
    r = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text


# --- Agent tools ---
@tool
def analyze_sentiment(text: str) -> str:
    """Return the sentiment of a piece of text."""
    return sentiment(text)[0]["label"]


@tool
def embed_text(text: str) -> list:
    """Return an embedding vector for text."""
    return embedder.encode(text).tolist()


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [analyze_sentiment, embed_text]

if __name__ == "__main__":
    print(ask_gpt("Summarize: AI BOMs list models, datasets and tools."))
    print(ask_claude("What is an AIBOM?"))
