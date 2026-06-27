import json
from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import asdict

from fastapi import FastAPI, BackgroundTasks, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from openai import OpenAI

from generation import GeneratorConfig, IterativeGenerator, QueryAnswer, PROMPT_DIR

app = FastAPI(title="Literature Generation API")

# Setup templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
generator: Optional[IterativeGenerator] = None
query_answer: Optional[QueryAnswer] = None
is_generating: bool = False
current_progress: Dict[str, Any] = {
    "epoch": 0,
    "iteration": 0,
    "total_epochs": 0,
    "total_iterations": 0,
    "status": "idle"
}

# Request/Response Models
class ConfigUpdate(BaseModel):
    config: Dict[str, Any]
    save: bool = False

class PromptUpdate(BaseModel):
    template_name: str
    content: str

class QueryRequest(BaseModel):
    query: str

# Initialization functions
def initialize_services(config: GeneratorConfig):
    global generator, query_answer
    if generator:
        generator.close()
    client = OpenAI()
    generator = IterativeGenerator(client, config)
    query_answer = QueryAnswer(client, config)

@app.on_event("startup")
async def startup_event():
    config = GeneratorConfig.load_config()
    initialize_services(config)

@app.on_event("shutdown")
async def shutdown_event():
    if generator:
        generator.close()

# Page 1: Config and Prompt Management
@app.get("/api/config")
async def get_config():
    """Get current configuration"""
    if not generator:
        raise HTTPException(status_code=500, detail="Generator not initialized")
    return asdict(generator.config)

@app.post("/api/config")
async def update_config(config_update: ConfigUpdate):
    """Update configuration"""
    config = GeneratorConfig.load_config()
    config.update(config_update.config, config_update.save)
    initialize_services(config)
    return {"status": "Configuration updated"}

@app.get("/api/prompt/{template_name}")
async def get_prompt(template_name: str):
    """Get specific prompt template"""
    if not generator:
        raise HTTPException(status_code=500, detail="Generator not initialized")
    
    if template_name == "preview":
        return {"preview": generator.create_prompt_preview()}

    if template_name not in generator.templates:
        raise HTTPException(status_code=404, detail="Template not found")
    return {"content": generator.templates[template_name]}

@app.post("/api/prompt")
async def update_prompt(prompt_update: PromptUpdate):
    """Update prompt template"""
    if not generator:
        raise HTTPException(status_code=500, detail="Generator not initialized")
    try:
        path = PROMPT_DIR / f"prompt-{prompt_update.template_name}.txt"
        path.write_text(prompt_update.content, encoding="utf-8")
        initialize_services(generator.config)
        return {"status": "Prompt updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update prompt: {str(e)}")

# Page 2: Generation Management
@app.get("/api/generation/list")
async def list_generations():
    """List all generations"""
    if not generator:
        raise HTTPException(status_code=500, detail="Generator not initialized")
    try:
        caches = generator.list_generation_caches()
        return {
            "generations": [
                {
                    "epoch": ep,
                    "iteration": it,
                    "content": content
                }
                for ep, it, content in caches
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list generations: {str(e)}")

@app.get("/api/generation/{epoch}/{iteration}")
async def get_generation(epoch: int, iteration: int):
    """Get specific generation result"""
    if not generator:
        raise HTTPException(status_code=500, detail="Generator not initialized")
    content = generator.get_generation_cache(epoch, iteration)
    if content is None:
        raise HTTPException(status_code=404, detail="Generation not found")
    return {"content": content}

async def run_generation():
    """Background task for running generation"""
    global is_generating, current_progress
    
    if is_generating:
        return
    
    is_generating = True
    try:
        total_iterations = generator.config.iterations_per_epoch
        
        for epoch in range(generator.config.epochs):
            current_progress.update({
                "epoch": epoch + 1,
                "total_epochs": generator.config.epochs
            })
            
            for iter_idx in range(total_iterations):
                current_progress.update({
                    "iteration": iter_idx + 1,
                    "total_iterations": total_iterations,
                    "status": f"Processing epoch {epoch + 1}, iteration {iter_idx + 1}"
                })
                generator.process_iteration(epoch, iter_idx)
    
    except Exception as e:
        current_progress["status"] = f"Error: {str(e)}"
    finally:
        is_generating = False
        current_progress["status"] = "idle"

@app.post("/api/generation/start")
async def start_generation(background_tasks: BackgroundTasks):
    """Start generation process"""
    if is_generating:
        raise HTTPException(status_code=400, detail="Generation already in progress")
    
    background_tasks.add_task(run_generation)
    return {"status": "Generation started"}

@app.get("/api/generation/progress")
async def get_progress():
    """Get current generation progress"""
    return current_progress

# Page 3: Query Management
@app.post("/api/query")
async def process_query(query_request: QueryRequest):
    """Process a query"""
    if not query_answer:
        raise HTTPException(status_code=500, detail="Query system not initialized")
    try:
        result = query_answer.process_query(query_request.query)
        return {"answer": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")

@app.get("/")
async def home(request: Request):
    """Serve the main page"""
    if not generator:
        config = GeneratorConfig.load_config()
        initialize_services(config)
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "config": asdict(generator.config) if generator else {},
        "is_generating": is_generating
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)