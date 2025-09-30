"""
ドキュメント処理用モジュール
PDF/TXT/CSVファイルを読み込み、チャンク分割してFAISSベクトルDBを構築
"""
import os
from typing import List, Optional
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document


class DocumentProcessor:
    """ドキュメントの読み込みとベクトルDB構築を担当するクラス"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_pdf(self, file_path: str) -> str:
        """PDFファイルを読み込んでテキストを抽出"""
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text

    def load_txt(self, file_path: str) -> str:
        """TXTファイルを読み込み"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def load_csv(self, file_path: str) -> str:
        """CSVファイルを読み込んで文字列に変換"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def load_document(self, file_path: str) -> str:
        """ファイル拡張子に応じてドキュメントを読み込み"""
        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.pdf':
            return self.load_pdf(file_path)
        elif ext == '.txt':
            return self.load_txt(file_path)
        elif ext == '.csv':
            return self.load_csv(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def split_documents(self, text: str, source: str) -> List[Document]:
        """テキストをチャンクに分割してDocumentオブジェクトのリストを作成"""
        chunks = self.text_splitter.split_text(text)
        documents = [
            Document(page_content=chunk, metadata={"source": source})
            for chunk in chunks
        ]
        return documents

    def create_vector_store(self, documents: List[Document],
                          embeddings: Optional[OpenAIEmbeddings] = None) -> FAISS:
        """DocumentリストからFAISSベクトルストアを構築"""
        if embeddings is None:
            embeddings = OpenAIEmbeddings()

        vector_store = FAISS.from_documents(documents, embeddings)
        return vector_store

    def process_files(self, file_paths: List[str]) -> FAISS:
        """
        複数のファイルを処理してベクトルストアを構築

        Args:
            file_paths: 処理するファイルパスのリスト

        Returns:
            構築されたFAISSベクトルストア
        """
        all_documents = []

        for file_path in file_paths:
            text = self.load_document(file_path)
            documents = self.split_documents(text, os.path.basename(file_path))
            all_documents.extend(documents)

        vector_store = self.create_vector_store(all_documents)
        return vector_store