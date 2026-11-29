from pathlib import Path
import dspy
from GraphCreation import get_GraphCreationService
from llm import get_llm_provider
import time

from objects import Document


def load_markdown_files(data_directory: Path) -> list[str]:
    """Reads all .md files in the given directory and returns a list of their contents."""
    texts = []
    if not data_directory.exists():
        print(f"Error: Directory {data_directory} not found.")
        return texts

    for file_path in data_directory.glob("*.md"):
        with open(file_path, "r", encoding="utf-8") as f:
            texts.append(f.read())

    return texts


class BenchGraphCreationSpeed:

    def __init__(self, data_directory: Path):
        self.texts = load_markdown_files(data_directory)
        self.num_files = len(self.texts)

    def bench(self, nrOfFiles: int):
        svc = get_GraphCreationService()
        start_time = time.perf_counter()
        for i, text in enumerate(self.texts):
            doc=Document(text=text, name="testfile")
            result = svc.createGraph(doc)
            print(result)
            if nrOfFiles == i + 1:
                break
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"    Total time: {total_time:.4f} seconds")



def main() -> None:
    current_dir = Path(__file__).parent
    data_dir = current_dir / "data"
    bench = BenchGraphCreationSpeed(data_directory=data_dir)
    bench.bench( nrOfFiles=1)

if __name__ == "__main__":
    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    main()
