import os
import json
from huggingface_hub import hf_hub_download, HfApi
import string

def fetch_ufo_data(output_file="ufo_training_data.txt", max_blocks=float('inf')):
    print(f"Fetching UFO OCR data from HuggingFace to {output_file}...")
    
    api = HfApi()
    repo_id = "reducto/ufocr"
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    json_files = [f for f in files if f.endswith(".json")]
    
    vocab = set("abcdefghijklmnopqrstuvwxyz0123456789 -.,:;!?_'\"()[]\n")
    
    total_blocks = 0
    total_chars = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for file_path in json_files:
            try:
                local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=file_path)
                with open(local_path, 'r', encoding='utf-8') as jf:
                    data = json.load(jf)
                
                # The data is a single dict or list
                if isinstance(data, dict):
                    rows = [data]
                elif isinstance(data, list):
                    rows = data
                else:
                    continue
                
                for row in rows:
                    api_result = row.get("result", {})
                    if not isinstance(api_result, dict):
                        continue
                    
                    inner_result = api_result.get("result", {})
                    if not isinstance(inner_result, dict):
                        continue
                        
                    chunks = inner_result.get("chunks", [])
                    for chunk in chunks:
                        blocks = chunk.get("blocks", [])
                        for block in blocks:
                            content = block.get("content", "")
                            if content:
                                clean_text = "".join(c if c in vocab else " " for c in content.lower())
                                clean_text = " ".join(clean_text.split())
                                
                                if len(clean_text) > 20:
                                    f.write(clean_text + "\n\n")
                                    total_chars += len(clean_text)
                                    total_blocks += 1
                                    
                            if total_blocks >= max_blocks:
                                print(f"Finished! Fetched {total_blocks} text blocks ({total_chars} characters).")
                                return
            except Exception as e:
                print(f"Failed to process {file_path}: {e}")

if __name__ == "__main__":
    fetch_ufo_data()
