from datasets import load_dataset

def load_frames_sample(n: int = 10, reasoning_type: str = None):
    """
    Load a sample of FRAMES benchmark questions.

    Args:
        n: number of samples to return
        reasoning_type: filter by type e.g. "Numerical reasoning", "Tabular reasoning", "Temporal reasoning", "Multiple constraints", "Post processing"
                        pass None to get all types
    """
    ds = load_dataset("google/frames-benchmark", split="test")
    if reasoning_type:
        # reasoning_types is a pipe-separated string like "Numerical reasoning | Tabular reasoning | Multiple constraints"
        def filter_fn(x):
            types = x.get("reasoning_types", "")
            return reasoning_type in str(types)
        ds = ds.filter(filter_fn)

    return ds.select(range(min(n, len(ds))))