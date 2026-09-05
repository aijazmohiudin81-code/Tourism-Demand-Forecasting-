"""
Data Loader Module
Responsible for loading CSV files, reading datasets, and supplying data to the application.
"""

from pathlib import Path
from typing import Union, BinaryIO
import pandas as pd
import sys

# Add project root to sys.path to resolve config
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DEFAULT_RAW_DATA_PATH, DEFAULT_SAMPLE_DATA_PATH, DEFAULT_PROCESSED_DATA_PATH


def load_csv_data(file_source: Union[str, Path, BinaryIO]) -> pd.DataFrame:
    """
    Load tourism data from a file path or file-like buffer (e.g., Streamlit UploadedFile).

    Args:
        file_source: File path (str/Path) or file-like object (BytesIO/StringIO).

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the specified file path does not exist.
        ValueError: If the file is empty or cannot be parsed as a CSV.
    """
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"The data file '{path}' was not found.")
        if path.stat().st_size == 0:
            raise ValueError(f"The file '{path.name}' is empty.")

    try:
        # Attempt reading with UTF-8 first
        df = pd.read_csv(file_source)
    except UnicodeDecodeError:
        # Fallback to latin-1 encoding if standard UTF-8 fails
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        df = pd.read_csv(file_source, encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ValueError("The provided CSV file contains no data or headers.")
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file: {str(e)}")

    if df.empty:
        raise ValueError("The loaded dataset has 0 rows.")

    return df


def load_raw_dataset() -> pd.DataFrame:
    """Load the default raw tourism dataset."""
    return load_csv_data(DEFAULT_RAW_DATA_PATH)


def load_processed_dataset() -> pd.DataFrame:
    """Load the preprocessed tourism dataset."""
    return load_csv_data(DEFAULT_PROCESSED_DATA_PATH)


def load_sample_dataset() -> pd.DataFrame:
    """Load the lightweight sample tourism dataset for testing/demos."""
    return load_csv_data(DEFAULT_SAMPLE_DATA_PATH)
