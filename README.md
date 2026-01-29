# KIRO Senior Data Scientist Technical Challenge

**Author:** Cédric GORMOND  
**Date:** 29/01/2026

Solutions for both exercises of the KIRO Senior Data Scientist technical challenge.

## Setup & Installation

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip
- Database file: `senior_ds_case_study_data.db` must be placed in `data/` folder

### 1. Clone and Setup Data

Place the database file in data/ folder. The file should be at: `data/senior_ds_case_study_data.db`

### 2. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or with pip
pip install -e .
```

**Dependency Groups:**
- `ml` - Machine learning libraries (pandas, sklearn, xgboost)
- `rag` - RAG system dependencies (sentence-transformers, ollama, pypdf)
- `lint` - Code quality tools (ruff)
- `dev` - All dependencies for development

### 3. Install Ollama (Required for Exercise 2)

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Start Ollama service
ollama serve

# Pull LLM model (in another terminal)
ollama pull llama3.1:8b
```

### 4. Code Quality Tools

```bash
# Format code
make format

# Check linting
make lint

# Auto-fix linting issues
make lint-fix

# Clean cache and notebook outputs
make clean
```

## Additional Information

### Both Exercises

**Notebooks:**
- `exercise_1_diabetes_prediction.ipynb` - ML model development and evaluation
- `exercise_2_rag_assistant.ipynb` - RAG system implementation and demos

**Note:** All design decisions, limitations, improvements, and detailed analysis are documented within the notebooks themselves.

### Code Quality

All code follows production standards:
- Type hints throughout
- One-line docstrings (standardized)
- Error handling with meaningful messages
- Structured logging
- Modular design with clear separation of concerns
- PEP 8 compliance via Ruff

**Thank you for reviewing this submission!**
