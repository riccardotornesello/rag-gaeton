import os
import sys
from time import sleep

import pathspec
from datapizza.core.embedder import BaseEmbedder
from datapizza.core.vectorstore import VectorConfig, Vectorstore
from datapizza.embedders import ChunkEmbedder
from datapizza.embedders.google import GoogleEmbedder
from datapizza.modules.parsers.docling import DoclingParser
from datapizza.modules.parsers.text_parser import TextParser
from datapizza.modules.splitters import NodeSplitter
from datapizza.pipeline import IngestionPipeline
from datapizza.vectorstores.qdrant import QdrantVectorstore

from modules.loaders.text_loader import TextLoader


def init_embedder(
    provider: str, api_key: str | None = None, model_name: str | None = None
) -> [BaseEmbedder, str]:
    # TODO: support more providers and use a local one by default

    api_key = api_key or os.getenv("EMBEDDER_API_KEY") or os.getenv("API_KEY")
    model_name = model_name or os.getenv("EMBEDDER_MODEL_NAME")

    match provider:
        case "GOOGLE":
            if not api_key:
                raise ValueError("API key for rewriter is not set.")

            model_name = model_name or "gemini-embedding-001"

            return (
                GoogleEmbedder(
                    api_key=api_key,
                    model_name=model_name,
                ),
                model_name,
            )

        case _:
            raise ValueError(f"Unsupported provider: {provider}")


def init_vectorstore(
    vectorstore_type: str,
    location: str,
    collection_name: str,
    vector_name: str,
    embedding_dimensions: int,
) -> Vectorstore:
    match vectorstore_type:
        case "qdrant":
            vectorstore = QdrantVectorstore(location=location)
            vectorstore.create_collection(
                collection_name,
                vector_config=[
                    VectorConfig(name=vector_name, dimensions=embedding_dimensions)
                ],
            )
            return vectorstore

        case _:
            raise ValueError(f"Unsupported vectorstore: {vectorstore}")


def ingest(
    source: str,
    embedder_client: BaseEmbedder,
    vectorstore: Vectorstore,
    collection_name: str,
    max_char: int = 1000,
    metadata: dict | None = None,
):
    modules = []

    file_extension = source.split(".")[-1].lower()
    docling_extensions = [
        "pdf",
        "docx",
        "doc",
        "xlsx",
        "pptx",
        "ppt",
        "md",
        "adoc",
        "asciidoc",
        "asc",
        "html",
        "xhtml",
        "csv",
        "png",
        "jpg",
        "jpeg",
        "tiff",
        "bmp",
        "webp",
    ]
    if file_extension in docling_extensions:
        modules.extend([DoclingParser()])
    else:
        modules.extend([TextLoader(), TextParser()])

    modules.extend(
        [
            # TODO: media captioner
            NodeSplitter(max_char=max_char),
            ChunkEmbedder(client=embedder_client),
        ]
    )

    ingestion_pipeline = IngestionPipeline(
        modules=modules,
        vector_store=vectorstore,
        collection_name=collection_name,
    )

    try:
        ingestion_pipeline.run(source, metadata={**(metadata or {}), "source": source})
    except Exception as e:
        # TODO: retry later with backoff
        status_code = getattr(e, "code", None)
        if status_code == 429:
            print(f"Rate limit exceeded when ingesting {source}. Skipping.")
            sleep(10)
        else:
            print(f"Error ingesting {source}: {e}")


def get_files_recursive(root_path, use_gitignore=True):
    """
    Returns a list of file paths in the given root_path, recursively.
    If use_gitignore is True, it will look for a .gitignore file in the root_path
    and exclude files and directories based on its rules.

    Args:
        root_path (str): The root directory path to scan.
        use_gitignore (bool): If True, looks for a .gitignore in the root and excludes files.

    Returns:
        list: List of strings with the full paths of the files.
    """
    file_paths = []
    spec = None

    # 1. Load the .gitignore if requested and exists
    if use_gitignore:
        gitignore_path = os.path.join(root_path, ".gitignore")
        if os.path.exists(gitignore_path):
            with open(gitignore_path) as f:
                # Use pathspec to interpret gitignore syntax
                spec = pathspec.PathSpec.from_lines("gitwildmatch", f)

    # 2. Walk the directory
    for root, dirs, files in os.walk(root_path):
        # Calculate the relative path from the starting folder (needed for matching)
        rel_root = os.path.relpath(root, root_path)

        # If we are in the root itself, the relative path is ".", we normalize it to an empty string
        if rel_root == ".":
            rel_root = ""

        # 3. FILTER DIRECTORIES (Optimization)
        # Modify 'dirs' in-place to prevent os.walk from entering ignored directories
        if spec:
            # Identify directories to remove
            dirs_to_remove = []
            for d in dirs:
                path_to_check = os.path.join(rel_root, d)
                # Add trailing slash to indicate it's a directory
                if spec.match_file(path_to_check + "/"):
                    dirs_to_remove.append(d)

            # Remove ignored directories from the traversal list
            for d in dirs_to_remove:
                dirs.remove(d)

        # 4. FILTER FILES
        for filename in files:
            path_to_check = os.path.join(rel_root, filename)

            # If we have a .gitignore and the file matches, skip it
            if spec and spec.match_file(path_to_check):
                continue

            # Add the absolute (or relative, depending on preference) path
            full_path = os.path.join(root, filename)
            file_paths.append(full_path)

    return file_paths


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag.py <file_path>")
        sys.exit(1)

    # Configuration
    rewriter_provider = "GOOGLE"
    embedder_provider = "GOOGLE"
    collection_name = "my_documents"
    embedding_dimensions = 3072

    # List of files to ingest
    folder_path = sys.argv[1]
    file_paths = get_files_recursive(folder_path, use_gitignore=True)
    print(f"Files to ingest: {len(file_paths)}")

    # Initialize components
    embedder, model_name = init_embedder(embedder_provider)

    vectorstore = init_vectorstore(
        vectorstore_type="qdrant",
        location=":memory:",
        collection_name=collection_name,
        vector_name=model_name,
        embedding_dimensions=embedding_dimensions,
    )

    # Ingest data
    # TODO: support different file types
    # TODO: remove old versions
    # TODO: batch ingestion

    file_paths = [x for x in file_paths if x.endswith(".md")]
    print(f"Ingesting {len(file_paths)} files...")

    for file_path in file_paths:
        ingest(
            source=file_path,
            embedder_client=embedder,
            vectorstore=vectorstore,
            collection_name=collection_name,
        )

    print("Ingestion completed...")
