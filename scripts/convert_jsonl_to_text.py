#!/usr/bin/env python3
"""
Convert JSONL dataset files to plain text files for Rust data engine.
Each JSONL line becomes a separate .txt file.
"""

import os
import json
import argparse
from pathlib import Path


def convert_jsonl_to_text(input_dir: str, output_dir: str, max_files: int = None):
    """Convert all JSONL files in input_dir to individual text files in output_dir."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    jsonl_files = list(input_path.glob("*.jsonl"))
    print(f"Found {len(jsonl_files)} JSONL files")
    
    file_count = 0
    
    for jsonl_file in jsonl_files:
        print(f"Processing {jsonl_file.name}...")
        
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f):
                if max_files and file_count >= max_files:
                    print(f"Reached max files limit: {max_files}")
                    return
                
                try:
                    data = json.loads(line.strip())
                    text = data.get("text", "").strip()
                    
                    if text and len(text) > 100:
                        # Create individual text file
                        out_file = output_path / f"{jsonl_file.stem}_{file_count:06d}.txt"
                        with open(out_file, "w", encoding="utf-8") as out:
                            out.write(text)
                        file_count += 1
                        
                        if file_count % 1000 == 0:
                            print(f"  Created {file_count} files...")
                            
                except json.JSONDecodeError:
                    continue
    
    print(f"\nDone! Created {file_count} text files in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert JSONL to text files for data engine")
    parser.add_argument("--input-dir", default="./data/raw", help="Input directory with JSONL files")
    parser.add_argument("--output-dir", default="./data/text", help="Output directory for text files")
    parser.add_argument("--max-files", type=int, default=None, help="Maximum files to create")
    
    args = parser.parse_args()
    
    convert_jsonl_to_text(args.input_dir, args.output_dir, args.max_files)


if __name__ == "__main__":
    main()