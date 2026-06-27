import os
from pathlib import Path
import json
from typing import List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from openai import OpenAI
from rall.agent.chunk import KnowledgeSegment, KnowledgeID
from rall import set_connection
from tqdm import tqdm
from jinja2 import Environment, FileSystemLoader

if os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
if os.getenv("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = os.getenv("OPENAI_BASE_URL")

from dataclasses import asdict, field

PROMPT_DIR = Path("prompt")
LOG_DIR = Path("log")

def escape_CLRF(text: str) -> str:
    return text.replace("\r\n", "\n")

def get_literature_titles(conn, docs_ids: List[str]) -> List[str]:
    titles = []
    query = f"""
    SELECT title FROM metadata_research_article WHERE docs_id = %s
    """
    with conn.cursor() as cursor:
        for docs_id in docs_ids:
            cursor.execute(query, (docs_id,))
            result = cursor.fetchone()
            titles.append(result[0])
    return titles

@dataclass
class GeneratorConfig:
    """Configuration for the generator"""
    batch_size: int = 10  # Number of documents to process in each iteration
    total_docs: int = 100  # Top K documents to use for training
    epochs: int = 10     # Number of complete passes through the data
    model: str = "gemini-2.5-pro"
    temperature: float = 1
    project_name: str = "generations"  # Directory for storing generation results
    docs_id_file: str = "examples/judge_decisions.example.json"  # File containing docs IDs to use
    is_blank: bool = False
    
    @property
    def iterations_per_epoch(self) -> int:
        """Calculate number of iterations needed per epoch"""
        if self.batch_size <= 0:
            return 0
        return (self.total_docs + self.batch_size - 1) // self.batch_size
    
    @classmethod
    def load_config(cls, config_path: str = "generator_config.json") -> "GeneratorConfig":
        """Load configuration from a JSON file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
                return cls(**config_dict)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error encountered: {e}, using default configuration")
            return cls()
    
    def save_config(self, config_path: str = "generator_config.json") -> None:
        """Save current configuration to a JSON file"""
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(self), f, indent=2)
            print(f"Configuration saved to {config_path}")
        except Exception as e:
            print(f"Error saving configuration: {e}")
    
    def update(self, custom_config: dict = None, save: bool = False) -> None:
        """Update configuration with custom values and optionally save"""
        if custom_config:
            # Only update fields that exist in the class
            valid_fields = set(self.__dataclass_fields__.keys())
            for key, value in custom_config.items():
                if key in valid_fields:
                    setattr(self, key, value)
        
        if save:
            self.save_config()

class IterativeGenerator:
    def __init__(self, client: OpenAI, config: GeneratorConfig):
        self.client = client
        self.config = config
        self.current_generation = ""
        
        # Setup database and files
        self.conn = set_connection()
        self.segment = KnowledgeSegment(self.conn)
        self.segment.load()
        
        # Setup Jinja2 environment
        self.env = Environment(loader=FileSystemLoader(str(PROMPT_DIR)))
        
        # Initialize templates dictionary
        self.templates = {}
        
        # Load and prepare document IDs
        self.available_docs_ids = self.load_docs_ids()  # All available docs
        self.training_docs_ids = self.prepare_training_docs()  # Top K docs for training
        self.current_batch_ids = []  # Current batch being processed
              
        # Define required files and their default content
        required_files = {
            'template': (PROMPT_DIR / "prompt-template.txt", "# Template content here."),
            'domain': (PROMPT_DIR / "prompt-domain.txt", "materials science"),
            'how_to_update': (PROMPT_DIR / "prompt-how_to_update.txt", "# Update the guiding with new literatures."),
            'role': (PROMPT_DIR / "prompt-role.txt", "You are a helpful assistant.")
        }
        
        # Ensure all required files exist and load them
        for key, (filename, default_content) in required_files.items():
            file_path = Path(filename)
            if not file_path.exists():
                file_path.write_text(default_content, encoding="utf-8")
                print(f"Created empty {filename}")
            content = file_path.read_text(encoding="utf-8")
            self.templates[key] = content.strip() if key in ['domain', 'role'] else content
            
        # Load the main iteration template
        self.templates['iter'] = self.env.get_template("prompt-iter.txt")
        self.templates['iter_preview'] = self.env.get_template("prompt-iter-preview.txt")
        
        # Create output directory
        self.project_dir = LOG_DIR / config.project_name
        self.project_dir.mkdir(exist_ok=True)

    def load_docs_ids(self) -> List[str]:
        """Load all available document IDs from the specified JSON file"""
        try:
            if not self.config.docs_id_file:
                return []
                
            with open(self.config.docs_id_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'kept_docs' in data:
                    return data['kept_docs']
                return []
        except Exception as e:
            print(f"Error loading docs IDs: {e}")
            return []
            
    def prepare_training_docs(self) -> List[str]:
        """Select top K documents for training based on config.total_docs"""
        if not self.available_docs_ids:
            return []
        return self.available_docs_ids[:self.config.total_docs]
        
    def get_batch_for_iteration(self, epoch: int, iteration: int) -> List[str]:
        """Get document IDs for the current batch"""
        if not self.training_docs_ids:
            return []
            
        start_idx = iteration * self.config.batch_size
        end_idx = min(start_idx + self.config.batch_size, len(self.training_docs_ids))
        
        if start_idx >= len(self.training_docs_ids):
            return []
            
        return self.training_docs_ids[start_idx:end_idx]
    
    def get_content(self, docs_ids: List[str]) -> List[tuple[str, str, str]]:
        """Get preparation content and titles for a batch of documents"""
        if self.config.is_blank:
            return []
            
        contents = []
        for docs_id in docs_ids:
            try:
                # Get title
                title = get_literature_titles(self.conn, [docs_id])[0]
                
                # Get content
                knowledge_id = KnowledgeID(docs_id, 'preparation', 'null')
                if content := self.segment[knowledge_id]:
                    contents.append((docs_id, title, content))
            except Exception as e:
                print(f"Error getting content for {docs_id}: {e}")
                continue
        return contents
    
    def format_literature(self, contents: List[tuple[str, str, str]]) -> str:
        """Format literature with separators and numbering"""
        if self.config.is_blank:
            return "No literature provided - Baseline generation"
            
        formatted_texts = []
        for idx, (docs_id, title, content) in enumerate(contents, 1):
            formatted_text = f"""
Literature #{idx} [ID: {docs_id}]
Title: {title}
{'-' * 40}
{content}
{'-' * 40}
"""
            formatted_texts.append(formatted_text)
        
        return "\n".join(formatted_texts)
    
    def create_prompt(self, literature_batch: List[tuple[str, str, str]]) -> str:
        """Create the complete prompt using Jinja2 template"""
        # Format literature
        literature_text = self.format_literature(literature_batch)
            
        # Get previous analysis
        previous_analysis = self.current_generation
        
        # Prepare template variables
        template_vars = {
            'has_previous': bool(previous_analysis),
            'previous_analysis': previous_analysis,
            'template': self.templates['template'],
            'literature': literature_text,
            'domain': self.templates['domain'],
            'how_to_update': self.templates['how_to_update']
        }
        
        # Render template and ensure proper line endings
        rendered = self.templates['iter'].render(**template_vars)
        return escape_CLRF(rendered)
        
    def create_prompt_preview(self) -> str:
        """Create a preview of the prompt with optional placeholders"""
        template_vars = {
            'previous_analysis': "[The previous analysis will be displayed here.]",
            'template': self.templates['template'],
            'literature': "[The literature will be displayed here.]",
            'domain': self.templates['domain'],
            'how_to_update': self.templates['how_to_update']            
        }

        rendered = self.templates['iter_preview'].render(**template_vars)
        return escape_CLRF(rendered)
    
    def generate(self, prompt: str) -> str:
        """Generate content using OpenAI"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": self.templates['role']},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature
            )
            print(response)
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error in OpenAI call: {e}")
            return ""
    
    def save_result(self, content: str, epoch: int, iteration: int) -> None:
        """Save generation result and progress information"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save generation result
        result_text = f"""Epoch: {epoch + 1}
Iteration: {iteration + 1}
Timestamp: {timestamp}
Generation Type: {"Blank Baseline" if self.config.is_blank else "Literature-based"}

Generated Content:
{content}

{"="*50}
"""
        # Save as both detailed record and latest state
        self.project_dir.joinpath(f"detail_{epoch+1}_{iteration+1}.txt").write_text(result_text, encoding="utf-8")
        self.project_dir.joinpath(f"latest_{epoch+1}.txt").write_text(result_text, encoding="utf-8")
        
        # Update progress
        progress_text = f"""Current Progress:
Epoch: {epoch + 1}
Iteration: {iteration + 1}
Timestamp: {timestamp}
Generation Type: {"Blank Baseline" if self.config.is_blank else "Literature-based"}

Latest Generation:
{content}
"""
        self.project_dir.joinpath("progress.txt").write_text(progress_text, encoding="utf-8")
    
    def process_iteration(self, epoch: int, iteration: int) -> None:
        """Process a single iteration of documents"""
        if self.config.is_blank and iteration > 0:
            return
            
        # Get current batch
        self.current_batch_ids = self.get_batch_for_iteration(epoch, iteration)
        if not self.current_batch_ids:
            return
            
        # Get content for current batch
        contents = self.get_content(self.current_batch_ids)
        
        # Create prompt
        prompt = self.create_prompt(contents)
        
        # Generate and save if successful
        if generation := self.generate(prompt):
            self.current_generation = generation
            self.save_result(generation, epoch, iteration)

    def list_generation_caches(self) -> List[Tuple[int, int, str]]:
        """List all generation cache"""
        caches = []
        for path in self.project_dir.glob("detail_*_*.txt"):
            ep, it = path.stem.split("_")[1:]
            caches.append((int(ep), int(it), path.read_text(encoding="utf-8")))
        return caches
    
    def get_generation_cache(self, epoch: int, iteration: int) -> str:
        """Get the path to a specific generation file"""
        path = self.project_dir.joinpath(f"detail_{epoch+1}_{iteration+1}.txt")
        if path.exists():
            return path.read_text(encoding="utf-8")
        return None
    
    # def get_progress(self) -> str:
    #     """Get current progress"""
    #     path = self.output_dir.joinpath("progress.txt")
    #     if path.exists():
    #         return path.read_text(encoding="utf-8")
    #     return "No progress yet"
    
    def close(self):
        """Close database connection"""
        self.conn.close()

class QueryAnswer:
    def __init__(self, client: OpenAI, config: GeneratorConfig):
        self.client = client
        self.config = config
        self.project_dir = LOG_DIR / config.project_name
        self.project_dir.mkdir(exist_ok=True)
        
        self.latest_guideline = self.get_latest_guideline()

        self.env = Environment(loader=FileSystemLoader(str(PROMPT_DIR)))

        self.query_template = self.env.get_template("prompt-query.txt")
        self.role_template = (PROMPT_DIR / "prompt-role.txt").read_text(encoding="utf-8")

    def get_latest_guideline(self) -> str:
        try:
            latest_num = max(int(path.stem.split("_")[1]) for path in self.project_dir.glob("latest_*.txt"))
            return self.project_dir.joinpath(f"latest_{latest_num}.txt").read_text(encoding="utf-8")
        except Exception:
            return ""
    
    def process_query(self, query: str) -> str:
        rendered = self.query_template.render(
            user_query=query,
            guideline=self.latest_guideline
        )
        prompt = [
            {"role": "system", "content": self.role_template},
            {"role": "user", "content": rendered}
        ]
        answer = self.generate(prompt)
        query_idx = self._get_next_query_index()
        path = self.project_dir.joinpath(f"query_{query_idx}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(answer)
        return answer

    def _get_next_query_index(self) -> int:
        existing = list(self.project_dir.glob("query_*.txt"))
        nums = []
        for p in existing:
            try:
                n = int(p.stem.split("_")[1])
                nums.append(n)
            except Exception:
                continue
        return max(nums, default=0) + 1

    def generate(self, prompt: list) -> str:
        content = self.client.chat.completions.create(
            model=self.config.model,
            messages=prompt,
            temperature=self.config.temperature
        )
        return content.choices[0].message.content
    


if __name__ == "__main__":
    config = GeneratorConfig.load_config()
    # config.save_config()
    config.update(
        {
            "epochs": 1,
            "batch_size": 4,
            "total_docs": 200,
            "model": "gemini-2.5-pro-preview-06-05",
            "temperature": 1,
            "project_name": "generations",
        },
        save=True
    )
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"])
    generator = IterativeGenerator(client, config)

    # num_epoch = config.epochs
    # iteration = config.iterations_per_epoch

    # for epoch in tqdm(range(num_epoch), desc="Epochs"):
    #     for iter_idx in tqdm(range(iteration), desc=f"Iterations (Epoch {epoch+1})", leave=False):
    #         generator.process_iteration(epoch, iter_idx)

    query_answer = QueryAnswer(client, config)
    # query_answer.process_query("What is the best way to make a BNNS?")
