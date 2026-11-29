from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


TEXT_SUFFIXES = {
    ".adoc",
    ".asciidoc",
    ".asc",
    ".txt",
    ".text",
    ".md",
    ".markdown",
    ".rst",
    ".org",
    ".tex",
    ".yaml",
    ".yml",
    ".json",
    ".jsonl",
    ".xml",
    ".csv",
    ".tsv",
    ".ini",
    ".cfg",
    ".conf",
    ".properties",
    ".toml",
    ".sql",
    ".graphql",
    ".gql",
    ".proto",
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".kt",
    ".kts",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".cs",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
}

KNOWN_BINARY_SUFFIXES = {
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".odt",
    ".ods",
    ".odp",
    ".zip",
    ".gz",
    ".tar",
    ".7z",
    ".rar",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".mp3",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".wav",
    ".class",
    ".jar",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
}

_ABORT = threading.Event()


@dataclass(frozen=True)
class SeederConfig:
    api_base_url: str
    api_path: str
    max_workers: int
    api_timeout_seconds: float
    api_wait_seconds: float
    request_max_attempts: int
    request_backoff_cap_seconds: float
    abort_after_consecutive_failures: int
    max_file_size_bytes: int

    def validate(self) -> None:
        if not self.api_base_url:
            raise ValueError("api_base_url must not be empty")
        if not self.api_path.startswith("/"):
            raise ValueError("api_path must start with a slash")
        if self.max_workers < 1:
            raise ValueError("max_workers must be positive")
        if self.api_timeout_seconds <= 0 or self.api_wait_seconds <= 0:
            raise ValueError("API timeout values must be positive")
        if self.request_max_attempts < 1:
            raise ValueError("request_max_attempts must be positive")
        if self.request_backoff_cap_seconds <= 0:
            raise ValueError("request_backoff_cap_seconds must be positive")
        if self.abort_after_consecutive_failures < 0:
            raise ValueError(
                "abort_after_consecutive_failures must not be negative"
            )
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive")


def wait_for_api(config: SeederConfig) -> None:
    """Wait until the Core service and its Neo4j dependency are ready."""
    url = f"{config.api_base_url}/health/ready"
    deadline = time.monotonic() + config.api_wait_seconds
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        try:
            response = requests.get(
                url,
                timeout=min(5.0, config.api_timeout_seconds),
            )
            response.raise_for_status()
            if response.json().get("status") == "ready":
                print(f"GraphRAG API is ready at {url}", flush=True)
                return
        except (requests.RequestException, ValueError) as error:
            last_error = error

        time.sleep(2.0)

    raise RuntimeError(
        f"GraphRAG API did not become ready within "
        f"{config.api_wait_seconds:g}s: {last_error}"
    )


def _post_with_retry(
    url: str,
    *,
    payload: dict[str, Any],
    config: SeederConfig,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    last_error: Exception | None = None

    for attempt in range(config.request_max_attempts):
        if _ABORT.is_set():
            raise RuntimeError(f"request to {url} skipped - run is aborting")

        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=config.api_timeout_seconds,
            )
            if 400 <= response.status_code < 500 and response.status_code != 429:
                raise ValueError(
                    f"request to {url} returned HTTP {response.status_code}: "
                    f"{response.text[:2000]}"
                )
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < config.request_max_attempts:
                time.sleep(
                    min(
                        config.request_backoff_cap_seconds,
                        2.0**attempt,
                    )
                )

    raise RuntimeError(
        f"request to {url} failed after "
        f"{config.request_max_attempts} attempts: {last_error}"
    ) from last_error


def _should_abort(config: SeederConfig, consecutive_failures: int) -> bool:
    return (
        config.abort_after_consecutive_failures > 0
        and consecutive_failures >= config.abort_after_consecutive_failures
    )


def build_api_request(
    text: str,
    title: str,
    api_path: str,
) -> tuple[str, dict[str, Any]]:
    # Der Bhb-Endpunkt verlangt eine Pflicht-URL je Dokument (MachOntologyIndexRequest.url);
    # hier der relative Pfad, den jedes Dokument ohnehin schon als title traegt.
    return api_path, {"name": title, "text": text, "url": title}


def send_text_to_api(
    text: str,
    title: str,
    config: SeederConfig,
) -> tuple[bool, dict[str, Any] | str]:
    try:
        path, payload = build_api_request(
            text=text,
            title=title,
            api_path=config.api_path,
        )
        response = _post_with_retry(
            f"{config.api_base_url}{path}",
            payload=payload,
            config=config,
        )
        return True, response.json()
    except (RuntimeError, ValueError, requests.JSONDecodeError) as error:
        return False, f"API error for {title!r}: {error}"


def iter_files(root: Path) -> list[Path]:
    """Return every regular file below root, recursively and deterministically."""
    return sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: str(path).lower(),
    )


def looks_binary(data: bytes) -> bool:
    """Cheap binary-file detection for unknown file extensions."""
    if b"\x00" in data:
        return True

    if not data:
        return False

    # Count uncommon control bytes. Newline, CR and tab are allowed.
    suspicious = sum(
        byte < 32 and byte not in (9, 10, 13)
        for byte in data[:8192]
    )
    return suspicious / min(len(data), 8192) > 0.10


def read_document(path: Path, config: SeederConfig) -> str | None:
    """Read a text document from disk.

    AsciiDoc and other known text formats are accepted explicitly. Files with
    unknown/no extensions are also accepted when their content looks textual,
    so files such as README, Makefile or extensionless documentation work too.
    Known binary/office formats are skipped.
    """
    suffix = path.suffix.lower()

    if suffix in KNOWN_BINARY_SUFFIXES:
        return None

    size = path.stat().st_size
    if size > config.max_file_size_bytes:
        raise ValueError(
            f"file is too large ({size} bytes; max={config.max_file_size_bytes})"
        )

    data = path.read_bytes()

    if suffix not in TEXT_SUFFIXES and looks_binary(data):
        return None

    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue

    return None


def load_document(
    path: Path,
    root: Path,
    config: SeederConfig,
) -> tuple[str, str] | None:
    text = read_document(path, config)
    if not text:
        return None


    title = path.relative_to(root).as_posix()
    return title, text


def run(config: SeederConfig, root_folder: Path) -> None:
    _ABORT.clear()

    root = root_folder.expanduser().resolve()
    if not root.exists():
        raise ValueError(f"folder does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"path is not a folder: {root}")

    wait_for_api(config)

    files = iter_files(root)
    endpoint = f"{config.api_base_url}{config.api_path}"

    print(f"Scanning folder recursively: {root}", flush=True)
    print(f"Found {len(files)} files.", flush=True)
    print(
        f"Indexing through {endpoint} with {config.max_workers} workers...",
        flush=True,
    )

    failures: list[str] = []
    skipped: list[str] = []
    consecutive_failures = 0
    success_count = 0
    aborted = False

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = {}

        for path in files:
            relative = path.relative_to(root).as_posix()
            try:
                document = load_document(path, root, config)
            except (OSError, ValueError) as error:
                failures.append(f"{relative}: {error}")
                print(f"[read error] {relative}: {error}", flush=True)
                continue

            if document is None:
                skipped.append(relative)
                print(f"[skip] {relative}", flush=True)
                continue

            title, text = document
            future = executor.submit(
                send_text_to_api,
                text,
                title,
                config,
            )
            futures[future] = title

        total = len(futures)
        print(
            f"Submitted {total} documents; skipped {len(skipped)} files.",
            flush=True,
        )

        completed = 0
        for future in as_completed(futures):
            completed += 1
            title = futures[future]
            success, result = future.result()

            if not success:
                failures.append(str(result))
                consecutive_failures += 1
                print(f"[{completed}/{total}] {result}", flush=True)

                if _should_abort(config, consecutive_failures):
                    aborted = True
                    _ABORT.set()
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                continue

            consecutive_failures = 0
            success_count += 1
            print(f"[{completed}/{total}] indexed: {title}", flush=True)

    print(
        f"Seeding finished: indexed={success_count}, "
        f"skipped={len(skipped)}, failed={len(failures)}.",
        flush=True,
    )

    if aborted:
        raise RuntimeError(
            f"aborted after {consecutive_failures} consecutive failures - "
            "restart the Job, it skips everything already indexed"
        )

    if failures:
        raise RuntimeError(f"{len(failures)} file(s) failed to index")


def main() -> None:
    root_folder = Path(r"E:\Studium\master\Master Thesis\prototype\database\graphdb\seeder\mach_bhb_seeder\docs")
    API_PATH_LIGHT_RAG_BASE = "/lightRag/index"
    api_path = "/meinERP/machSpecific/index"
    api_openie = "/meinERP/machSpecific/openIe/index"
    config = SeederConfig(
        api_base_url="http://127.0.0.1:8003",
        api_path=api_openie,

        max_workers=30,
        api_timeout_seconds=600.0,
        api_wait_seconds=600.0,
        request_max_attempts=6,
        request_backoff_cap_seconds=30.0,
        abort_after_consecutive_failures=0,
        max_file_size_bytes=10 * 1024 * 1024,
    )

    config.validate()
    run(config, root_folder)


if __name__ == "__main__":
    main()
