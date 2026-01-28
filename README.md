# AMI PriceHouse V1

## Project Structure

```
AMI-PriceHouse-V1/
├── main.py                 # Main entry point
├── pyproject.toml         # Project configuration
├── README.md              # Documentation
├── .python-version        # Python version specification
├── uv.lock                # Dependency lock file
└── scr/                   # Source code directory
    ├── datasets/          # Dataset handling module
    │   ├── __init__.py
    │   ├── Adult.py       # Adult dataset implementation
    │   └── base.py        # Base dataset class
    ├── model/             # Model module (empty)
    └── unitls/            # Utilities module
        ├── __init__.py
        └── model_utils.py # Model utilities
```

## Setup

### Prerequisites
- Python >= 3.11
- [uv package manager](https://github.com/astral-sh/uv)

### Installation

1. Clone the repository
2. Install dependencies using `uv`:
   ```bash
   uv sync
   ```

This command will install all dependencies specified in `pyproject.toml` and create a virtual environment.

## Usage

Run the main script:
```bash
uv run python main.py
```

