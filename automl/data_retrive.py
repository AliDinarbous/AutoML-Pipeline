import pandas as pd
import os
import glob
import numpy as np
from typing import Tuple, List


def _detect_and_parse_sparse(file_path: str) -> pd.DataFrame:
    """Detect and parse sparse format (index:value pairs).
    
    Expected format: each line contains space-separated index:value pairs.
    Example: 0:1.5 2:3.0 5:0.8
    
    Returns a dense DataFrame with NaN for missing indices.
    """
    rows = []
    max_index = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Parse sparse format
            row_dict = {}
            for token in line.split():
                if ':' in token:
                    try:
                        idx_str, val_str = token.split(':', 1)
                        idx = int(idx_str)
                        val = float(val_str)
                        row_dict[idx] = val
                        max_index = max(max_index, idx)
                    except (ValueError, IndexError):
                        raise ValueError(f"Invalid sparse format in {file_path}: '{token}'")
                else:
                    raise ValueError(f"Expected 'index:value' format but got '{token}' in {file_path}")
            
            rows.append(row_dict)
    
    # Create dense array from sparse data
    num_cols = max_index + 1
    dense_data = np.full((len(rows), num_cols), np.nan)
    
    for row_idx, row_dict in enumerate(rows):
        for col_idx, value in row_dict.items():
            dense_data[row_idx, col_idx] = value
    
    return pd.DataFrame(dense_data)


def _get_file_paths(file_path: str) -> tuple:
    """
    Get the paths of the required files in the given directory.
    Args:
        file_path (str): Path to the directory.
    Returns:
        tuple: A tuple containing the paths of the required files.
    Raises:
        FileNotFoundError: If any of the required files do not exist.
    """
    # verify that the directory exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Directory {file_path} does not exist.")

    # Use glob to find files with expected extensions. Allow any basename.
    data_candidates = glob.glob(os.path.join(file_path, "*.data"))
    solution_candidates = glob.glob(os.path.join(file_path, "*.solution"))
    type_candidates = glob.glob(os.path.join(file_path, "*.type"))

    if not data_candidates:
        raise FileNotFoundError(f"No .data file found in directory {file_path}")
    if not solution_candidates:
        raise FileNotFoundError(f"No .solution file found in directory {file_path}")
    if not type_candidates:
        raise FileNotFoundError(f"No .type file found in directory {file_path}")

    # If multiple matches exist, choose the first (deterministic sort)
    data_file = sorted(data_candidates)[0]
    solution_file = sorted(solution_candidates)[0]
    type_file = sorted(type_candidates)[0]

    return (data_file, solution_file, type_file)


def _read_table_try_multiple(file_path: str) -> pd.DataFrame:
    """Try reading a table with several sensible defaults.

    Tries sparse format first (if ':' detected), then whitespace-delimited, 
    then comma-separated. Returns DataFrame.
    """
    # First, peek at the file to detect format
    with open(file_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        if first_line and ':' in first_line:
            # Likely sparse format
            try:
                return _detect_and_parse_sparse(file_path)
            except Exception:
                pass  # Fall back to other formats
    
    # Try dense formats
    try:
        # use a regex separator for whitespace (preferred over deprecated delim_whitespace)
        return pd.read_csv(file_path, header=None, sep=r"\s+", engine='python')
    except Exception:
        pass
    try:
        return pd.read_csv(file_path, header=None)
    except Exception as e:
        raise ValueError(f"Unable to read table from {file_path}: {e}")


def format_file_data(data_file: str, solution_file: str, type_file: str) -> pd.DataFrame:
    """
    Format the data from the given files into a pandas DataFrame.
    Args:
        data_file (str): Path to the data file.
        solution_file (str): Path to the solution file.
        type_file (str): Path to the type file.
    Returns:
        pd.DataFrame: DataFrame containing the formatted data.
    """
    # Load the data with tolerant readers
    data = _read_table_try_multiple(data_file)
    solution = _read_table_try_multiple(solution_file)
    # types is expected to be one value per line; read file line-by-line
    with open(type_file, 'r', encoding='utf-8') as tf:
        type_list: List[str] = [line.strip() for line in tf if line.strip() != ""]

    # Rename the columns of the data DataFrame
    data.columns = [f"feature_{i}" for i in range(data.shape[1])]

    # Rename the columns of the solution DataFrame
    solution.columns = [f"target_{i}" for i in range(solution.shape[1])]

    # Validate row counts
    if data.shape[0] != solution.shape[0]:
        raise ValueError(f"Row count mismatch: data has {data.shape[0]} rows but solution has {solution.shape[0]} rows")

    # Concatenate the data and solution DataFrames
    df = pd.concat([data.reset_index(drop=True), solution.reset_index(drop=True)], axis=1)

    # Convert the columns to the appropriate types
    # type_list should contain one type label per feature column in data
    if len(type_list) != data.shape[1]:
        raise ValueError(f"Type count mismatch: {len(type_list)} types but data has {data.shape[1]} columns")

    for i, col_type in enumerate(type_list):
        col_name = f"feature_{i}"
        if col_type.lower() == "numerical":
            df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
        elif col_type.lower() == "categorical":
            df[col_name] = df[col_name].astype('category')
        elif col_type.lower() == "binary":
            df[col_name] = df[col_name].astype('bool')
        else:
            # Unknown type; keep as string but warn via exception to let caller handle
            raise ValueError(f"Unknown column type '{col_type}' for column {i} in {type_file}")


    return df


def load_data_file(data_file_path: str) -> pd.DataFrame:
    """
    Load data directly from a .data file into a pandas DataFrame.
    This function is useful for prediction when we don't have solution or type files.
    
    Args:
        data_file_path (str): Path to the .data file.
    Returns:
        pd.DataFrame: DataFrame containing the loaded data.
    """
    if not os.path.exists(data_file_path):
        raise FileNotFoundError(f"File {data_file_path} does not exist.")
    
    # Load the data
    data = _read_table_try_multiple(data_file_path)
    
    # Rename the columns
    data.columns = [f"feature_{i}" for i in range(data.shape[1])]
    
    return data


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from a directory into a pandas DataFrame.
    Args:
        file_path (str): Path to the directory containing data files.
    Returns:
        pd.DataFrame: DataFrame containing the loaded data.
    """

    """
    The directory structure is espected as follows:
    file_path/
        ├── file.data
        ├── file.solution
        └── file.type
    with:
        - file.data: contains the data, one line per row with space separated values.
        - file.solution: contains the solution, one line per row with space separated values.
        - file.type: contains the type of each column from the data file where:
            line n = type of column n
            type is one of {Numerical, Categorical}
    """

    # Get the paths of the required files
    data_file, solution_file, type_file = _get_file_paths(file_path)

    # Format the data from the files into a DataFrame
    df = format_file_data(data_file, solution_file, type_file)

    return df