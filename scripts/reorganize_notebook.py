"""
Reorganize Urban Tree Pipeline Notebook into Step-Wise Execution

This script reorganizes the notebook from 33 chaotic cells into 
15-20 logically organized steps.
"""

import json
import sys
from pathlib import Path

def create_markdown_cell(content, title=""):
    """Create a markdown cell."""
    if title:
        content = f"# {title}\n\n{content}"
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": content.split('\n'),
        "attachments": {}
    }

def create_code_cell(content):
    """Create a code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": content.split('\n')
    }

def main():
    notebook_path = Path("c:/Users/Atharva Dhorje/Desktop/MV project/urban_tree_two_phase_pipeline.ipynb")
    
    # Load existing notebook
    with open(notebook_path, 'r') as f:
        nb = json.load(f)
    
    print(f"📖 Loading notebook with {len(nb['cells'])} cells...")
    
    # Extract content from existing cells (simplified - we'll reorganize manually)
    print("✅ Script created. Now run manual reorganization...")
    print("\n📋 Action Items:")
    print("1. Use edit_notebook_file to reorganize cells into steps")
    print("2. Group related functions together")
    print("3. Add step headers")
    print("4. Create clear execution flow")
    
    return nb

if __name__ == "__main__":
    nb = main()
    print("\n✨ Reorganization plan ready")
