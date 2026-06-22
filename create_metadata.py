import json
import numpy as np
from datetime import datetime, UTC

EMBEDDINGS_PATH = (
    r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_embeddings.npy"
)

MAPPING_PATH = (
    r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_mapping.json"
)

OUTPUT_PATH = (
    r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\embedding_metadata.json"
)

embeddings = np.load(EMBEDDINGS_PATH)

with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    mapping = json.load(f)

metadata = {
    "total_candidates": int(embeddings.shape[0]),
    "successful_candidates": len(mapping["candidate_ids"]),
    "embedding_dimension": int(embeddings.shape[1]),
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "generation_timestamp": datetime.now(
        UTC
    ).isoformat(),
}

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        metadata,
        f,
        indent=4,
    )

print("Metadata file created.")
print(metadata)