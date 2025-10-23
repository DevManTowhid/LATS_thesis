import nltk
from datasets import load_dataset
from transformers import PegasusTokenizer
import pandas as pd
from tqdm import tqdm

# Initialize the tokenizer for the PEGASUS model
tokenizer = PegasusTokenizer.from_pretrained("google/pegasus-large")

# Function to preprocess text
def preprocess_text(text):
    """
    This function will clean the text, lowercasing it and removing unwanted characters.
    For PEGASUS, this may involve tokenization and truncation.
    """
    # Basic cleaning (can be expanded)
    text = text.strip().lower()  # Strip whitespace and convert to lowercase
    return text

# Function to tokenize the dataset
def tokenize_data(examples):
    """
    Tokenize the input and summary text to prepare it for PEGASUS fine-tuning.
    """
    # Tokenizing the article (input) and summary (output) with padding and truncation
    model_inputs = tokenizer(examples['article'], max_length=1024, truncation=True, padding="max_length")
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples['highlights'], max_length=256, truncation=True, padding="max_length")

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Example: Loading dataset from CSV files (after download and splitting into smaller parts)
def load_and_preprocess_data(data_paths):
    """
    Loads and preprocesses the dataset. This function loads the data from multiple CSV files,
    concatenates them, and then applies the preprocessing steps.
    """
    # Loading data from multiple CSV files
    dataframes = [pd.read_csv(path) for path in data_paths]
    df = pd.concat(dataframes, ignore_index=True)
    
    # Example of cleaning the text before tokenization (you may apply further text cleaning steps)
    df['article'] = df['article'].apply(preprocess_text)
    df['highlights'] = df['highlights'].apply(preprocess_text)

    # Convert to HuggingFace dataset
    from datasets import Dataset
    dataset = Dataset.from_pandas(df)

    # Apply the tokenizer
    tokenized_dataset = dataset.map(tokenize_data, batched=True)

    return tokenized_dataset

# Define paths for your smaller chunks of CSV data (Replace with actual file paths)
data_paths = [
    "path_to_data/chunk_0.csv", 
    "path_to_data/chunk_1.csv", 
    "path_to_data/chunk_2.csv"
]

# Load and preprocess the data
tokenized_dataset = load_and_preprocess_data(data_paths)

# Check the output
print(tokenized_dataset["train"][0])
