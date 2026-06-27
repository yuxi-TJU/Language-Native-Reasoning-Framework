from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_framework import Document, HybridRAGPipeline


documents = [
    Document(
        doc_id="sample-1",
        title="Ball milling exfoliation with urea",
        modules={
            "preparation": "Boron nitride powder was ball milled with urea. Washing removed residual organics.",
            "outcome": "The process improved thinning while keeping lateral size in a usable range.",
        },
        parameters={"additive": "urea", "method": "ball milling"},
    ),
    Document(
        doc_id="sample-2",
        title="Solvent sonication route",
        modules={
            "preparation": "Bulk boron nitride was sonicated in polar solvent and centrifuged.",
            "outcome": "The dispersion was stable but exfoliation efficiency was limited.",
        },
        parameters={"method": "sonication"},
    ),
]


pipeline = HybridRAGPipeline(documents)
results = pipeline.retrieve(
    "How can ball milling retain lateral size during BN exfoliation?",
    keyvalues=[{"keyword": "method", "value": "ball milling"}],
    top_k=2,
)

for result in results:
    print(f"{result['article_id']}: {result['title']} score={result['overall_score']:.3f}")

print("\nRetrieved context:\n")
print(pipeline.format_context(results))
