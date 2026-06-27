from pathlib import Path
import sys

ear_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ear_root))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from ear_framework import ExperienceConfig, FileEvidenceProvider, IterativeExperienceGenerator


config = ExperienceConfig(
    batch_size=2,
    total_docs=2,
    prompt_dir=str(ear_root / "prompts"),
    output_dir=str(ear_root / "outputs"),
)
provider = FileEvidenceProvider(Path(__file__).with_name("sample_evidence.json"))
generator = IterativeExperienceGenerator(config=config, provider=provider)

print(generator.create_prompt_preview())
