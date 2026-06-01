import os
import pickle
import logging

def setup_logger(name, log_file, level=logging.INFO):
    """Set up logger with console and file output."""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        logger.addHandler(handler)
        logger.addHandler(console_handler)

    return logger

def save_artifact(obj, filepath):
    """Serialize object to pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

class CustomUnpickler(pickle.Unpickler):
    """Custom unpickler to robustly handle class imports with or without 'src.' prefix."""
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if module.startswith("src."):
                alt_module = module[4:]
            else:
                alt_module = f"src.{module}"
            return super().find_class(alt_module, name)

def load_artifact(filepath):
    """Deserialize object from pickle file with robust namespace mapping."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Artifact not found at {filepath}")
    with open(filepath, 'rb') as f:
        return CustomUnpickler(f).load()

