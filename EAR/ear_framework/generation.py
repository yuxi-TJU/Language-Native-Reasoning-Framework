import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Protocol

from jinja2 import Environment, FileSystemLoader
from openai import OpenAI


@dataclass
class EvidenceRecord:
    docs_id: str
    title: str
    content: str


class EvidenceProvider(Protocol):
    def list_ids(self) -> List[str]:
        ...

    def get_records(self, docs_ids: List[str]) -> List[EvidenceRecord]:
        ...


class FileEvidenceProvider:
    """File-based provider for sample fixtures.

    The JSON file should contain a list of objects with docs_id, title and content.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records = self._load()

    def _load(self) -> List[EvidenceRecord]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [EvidenceRecord(**item) for item in data]

    def list_ids(self) -> List[str]:
        return [record.docs_id for record in self.records]

    def get_records(self, docs_ids: List[str]) -> List[EvidenceRecord]:
        selected = set(docs_ids)
        return [record for record in self.records if record.docs_id in selected]


@dataclass
class ExperienceConfig:
    batch_size: int = 10
    total_docs: int = 100
    epochs: int = 1
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    project_name: str = "sample_generation"
    prompt_dir: str = "prompts"
    output_dir: str = "outputs"
    is_blank: bool = False

    @property
    def iterations_per_epoch(self) -> int:
        if self.batch_size <= 0:
            return 0
        return (self.total_docs + self.batch_size - 1) // self.batch_size

    @classmethod
    def load(cls, config_path: str | Path) -> "ExperienceConfig":
        path = Path(config_path)
        if not path.exists():
            return cls()
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, config_path: str | Path) -> None:
        Path(config_path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class IterativeExperienceGenerator:
    def __init__(
        self,
        config: ExperienceConfig,
        provider: EvidenceProvider,
        client: OpenAI | None = None,
    ):
        self.config = config
        self.provider = provider
        self.client = client or OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        self.prompt_dir = Path(config.prompt_dir)
        self.output_dir = Path(config.output_dir) / config.project_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.current_generation = ""

        self.env = Environment(loader=FileSystemLoader(str(self.prompt_dir)))
        self.templates = {
            "template": self._read_prompt("prompt-template.txt"),
            "domain": self._read_prompt("prompt-domain.txt").strip(),
            "how_to_update": self._read_prompt("prompt-how_to_update.txt"),
            "role": self._read_prompt("prompt-role.txt").strip(),
            "iter": self.env.get_template("prompt-iter.txt"),
            "iter_preview": self.env.get_template("prompt-iter-preview.txt"),
        }

        self.training_docs_ids = self.provider.list_ids()[: config.total_docs]

    def _read_prompt(self, filename: str) -> str:
        path = self.prompt_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing prompt file: {path}")
        return path.read_text(encoding="utf-8")

    def get_batch_for_iteration(self, iteration: int) -> List[str]:
        start = iteration * self.config.batch_size
        end = min(start + self.config.batch_size, len(self.training_docs_ids))
        return self.training_docs_ids[start:end]

    def format_literature(self, records: List[EvidenceRecord]) -> str:
        if self.config.is_blank:
            return "No literature provided - baseline generation."
        blocks = []
        for index, record in enumerate(records, 1):
            blocks.append(
                f"Literature #{index} [ID: {record.docs_id}]\n"
                f"Title: {record.title}\n"
                f"{'-' * 40}\n{record.content}\n{'-' * 40}"
            )
        return "\n\n".join(blocks)

    def create_prompt(self, records: List[EvidenceRecord]) -> str:
        rendered = self.templates["iter"].render(
            has_previous=bool(self.current_generation),
            previous_analysis=self.current_generation,
            template=self.templates["template"],
            literature=self.format_literature(records),
            domain=self.templates["domain"],
            how_to_update=self.templates["how_to_update"],
        )
        return rendered.replace("\r\n", "\n")

    def create_prompt_preview(self) -> str:
        rendered = self.templates["iter"].render(
            has_previous=False,
            previous_analysis="[The previous analysis will be displayed here.]",
            template=self.templates["template"],
            literature="[The literature will be displayed here.]",
            domain=self.templates["domain"],
            how_to_update=self.templates["how_to_update"],
        )
        return rendered.replace("\r\n", "\n")

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self.templates["role"]},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content or ""

    def save_result(self, content: str, epoch: int, iteration: int) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        text = (
            f"Epoch: {epoch + 1}\n"
            f"Iteration: {iteration + 1}\n"
            f"Timestamp: {timestamp}\n\n"
            f"Generated Content:\n{content}\n"
        )
        self.output_dir.joinpath(f"detail_{epoch + 1}_{iteration + 1}.txt").write_text(text, encoding="utf-8")
        self.output_dir.joinpath(f"latest_{epoch + 1}.txt").write_text(text, encoding="utf-8")

    def process_iteration(self, epoch: int, iteration: int) -> str:
        docs_ids = self.get_batch_for_iteration(iteration)
        records = self.provider.get_records(docs_ids)
        prompt = self.create_prompt(records)
        content = self.generate(prompt)
        if content:
            self.current_generation = content
            self.save_result(content, epoch, iteration)
        return content


class GuidelineQueryEngine:
    def __init__(self, config: ExperienceConfig, client: OpenAI | None = None):
        self.config = config
        self.client = client or OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        self.prompt_dir = Path(config.prompt_dir)
        self.output_dir = Path(config.output_dir) / config.project_name
        self.env = Environment(loader=FileSystemLoader(str(self.prompt_dir)))
        self.query_template = self.env.get_template("prompt-query.txt")
        self.role = self.prompt_dir.joinpath("prompt-role.txt").read_text(encoding="utf-8")

    def latest_guideline(self) -> str:
        latest = sorted(self.output_dir.glob("latest_*.txt"))
        return latest[-1].read_text(encoding="utf-8") if latest else ""

    def answer(self, user_query: str) -> str:
        prompt = self.query_template.render(user_query=user_query, guideline=self.latest_guideline())
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self.role},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
        )
        return response.choices[0].message.content or ""
