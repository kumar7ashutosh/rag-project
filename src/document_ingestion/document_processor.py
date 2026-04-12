import re
from typing import List, Union
from pathlib import Path

from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document

# Regex to extract URLs from text
URL_PATTERN = re.compile(r"https?://\S+")


class DocumentProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    # ---------- LOADERS ----------

    def load_from_url(self, url: str) -> List[Document]:
        return WebBaseLoader(url).load()

    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        return TextLoader(str(file_path), encoding="utf-8").load()

    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        return PyPDFLoader(str(file_path)).load()

    def load_from_docx(self, file_path: Union[str, Path]) -> List[Document]:
        return Docx2txtLoader(str(file_path)).load()
    # ---------- CORE PIPELINE ----------

    def load_documents(self, sources: List[str]) -> List[Document]:
        docs: List[Document] = []

        for src in sources:

            # -------- URL --------
            if src.startswith(("http://", "https://")):
                docs.extend(self.load_from_url(src))
                continue

            path = Path(src)

            if not path.exists():
                raise ValueError(f"Path does not exist: {src}")

            # -------- DIRECTORY --------
            if path.is_dir():
                files = path.rglob("*")  # recursive
            else:
                files = [path]

            # -------- PROCESS FILES --------
            for file in files:
                if not file.is_file():
                    continue

                suffix = file.suffix.lower()

                # ---- PDF ----
                if suffix == ".pdf":
                    pdf_docs = self.load_from_pdf(file)

                    for doc in pdf_docs:
                        text = doc.page_content
                        urls = URL_PATTERN.findall(text)

                        # If URLs found inside PDF → load them too
                        if urls:
                            for url in urls:
                                docs.extend(self.load_from_url(url))

                        docs.append(doc)

                # ---- TXT ----
                elif suffix == ".txt":
                    txt_docs = self.load_from_txt(file)

                    for doc in txt_docs:
                        text = doc.page_content
                        urls = URL_PATTERN.findall(text)

                        if urls:
                            for url in urls:
                                docs.extend(self.load_from_url(url))
                        else:
                            docs.append(doc)
                elif suffix == ".docx":
                    docx_docs = self.load_from_docx(file)

                    for doc in docx_docs:
                        text = doc.page_content
                        urls = URL_PATTERN.findall(text)

                        if urls:
                            for url in urls:
                                docs.extend(self.load_from_url(url))

                        docs.append(doc)
        return docs

    # ---------- SPLITTING ----------

    def split_documents(self, documents: List[Document]) -> List[Document]:
        return self.splitter.split_documents(documents)

    def process(self, sources: List[str]) -> List[Document]:
        docs = self.load_documents(sources)
        return self.split_documents(docs)


# ---------- TEST ----------
# if __name__ == "__main__":
#     try:
#         processor = DocumentProcessor()

#         sources = ["data/url.txt"]  # directory OR file OR URL

#         docs = processor.load_documents(sources)
#         print(f"Loaded {len(docs)} documents")

#         chunks = processor.split_documents(docs)
#         print(f"Created {len(chunks)} chunks")
        
#         process=processor.process(sources)
#         print(f"---------------------------------{process}---------------------------------",end=" ")
#         if chunks:
#             print("\n--- Sample Chunk ---")
#             # print(chunks[0].page_content[:300])

#     except Exception as e:
#         print(f"Error: {e}")