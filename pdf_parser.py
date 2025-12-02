# pdf_parser.py → OFFICIALLY RECOMMENDED + ALL-MiniLM-L6-v2 COMPATIBLE

from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import PictureItem, TableItem
from docling.chunking import HybridChunker

# ← YE SABSE ZAROORI IMPORTS (official way)
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

import hashlib
from PIL import Image
import os
import logging

# CONFIG
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ← YE EK BAAR LOAD KAR LO (fast + cached)
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_hf_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_ID)

class PDFParser:   
    def __init__(self, chunk_size=512, image_scale=2.0):  # 512 best for MiniLM
        self.chunk_size = chunk_size
        self.image_scale = image_scale
    
    @staticmethod
    def calculate_file_hash(file_path):
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                sha256.update(block)
        return sha256.hexdigest()
    
    def parse_pdf(self, pdf_path, document_title=None):
        file_path = Path(pdf_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        file_hash = self.calculate_file_hash(pdf_path)
        file_size = file_path.stat().st_size
        document_title = document_title or file_path.stem
        
        logger.info(f"Parsing: {file_path.name} ({file_size / 1024 / 1024:.1f} MB)")

        # BEST PIPELINE FOR 2025
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.do_cell_matching = True
        pipeline_options.images_scale = self.image_scale
        pipeline_options.generate_picture_images = True

        doc_converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )
        
        result = doc_converter.convert(pdf_path)
        doc = result.document
        total_pages = len(getattr(doc, 'pages', []))

        text_chunks = self._extract_text_chunks(doc)
        images_data = self._extract_images(doc, file_hash)
        tables_data = self._extract_tables(doc)

        document_data = {
            'title': document_title,
            'source': str(file_path.absolute()),
            'content': '\n\n'.join(c['content'][:500] for c in text_chunks[:3]),
            'metadata': {
                'filename': file_path.name,
                'file_hash': file_hash,
                'file_size_bytes': file_size,
                'total_pages': total_pages,
                'total_chunks': len(text_chunks),
                'total_images': len(images_data),
                'total_tables': len(tables_data),
                'embedding_model': EMBEDDING_MODEL_ID,
            }
        }

        logger.info(f"Parsing Complete | Pages: {total_pages} | Chunks: {len(text_chunks)} | Images: {len(images_data)} | Tables: {len(tables_data)}")
        
        return {
            'document': document_data,
            'chunks': text_chunks,
            'images': images_data,
            'tables': tables_data
        }

    def _extract_text_chunks(self, doc):
        """OFFICIAL DOCLING WAY → PERFECTLY ALIGNED WITH all-MiniLM-L6-v2"""
        
        # ← YE HAI OFFICIAL AUR SABSE ACCURATE TARIKA
        hf_tokenizer_wrapper = HuggingFaceTokenizer(
            tokenizer=_hf_tokenizer,
            max_tokens=self.chunk_size
        )

        chunker = HybridChunker(
            tokenizer=hf_tokenizer_wrapper,   # ← 100% aligned with embedding model
            max_tokens=self.chunk_size,
            merge_peers=True
        )
        
        chunks = []
        for idx, chunk in enumerate(chunker.chunk(doc)):
            page_no = None
            if hasattr(chunk, 'meta') and chunk.meta and chunk.meta.doc_items:
                item = chunk.meta.doc_items[0]
                if hasattr(item, 'prov') and item.prov:
                    page_no = item.prov[0].page_no + 1

            # Exact token count using same tokenizer as embeddings
            token_count = len(_hf_tokenizer.encode(chunk.text))

            chunks.append({
                'content': chunk.text.strip(),
                'chunk_index': idx,
                'metadata': {
                    'page_number': page_no,
                    'chunk_type': 'hybrid'
                },
                'token_count': token_count
            })
        return chunks

    def _extract_images(self, doc, file_hash):
        images_dir = Path("extracted_images") / file_hash
        images_dir.mkdir(parents=True, exist_ok=True)
        images = []
        
        for idx, (element, _) in enumerate(doc.iterate_items()):
            if isinstance(element, PictureItem):
                try:
                    img_path = images_dir / f"fig_{idx:04d}.png"
                    element.get_image(doc).save(img_path, "PNG")
                    w, h = Image.open(img_path).size
                    page_no = element.prov[0].page_no + 1 if element.prov else None
                    
                    images.append({
                        'image_path': str(img_path),
                        'description': getattr(element, 'text', '') or '',
                        'metadata': {
                            'page_number': page_no,
                            'width': w,
                            'height': h,
                            'image_index': idx
                        }
                    })
                except Exception as e:
                    logger.warning(f"Image {idx} failed: {e}")
        return images

    def _extract_tables(self, doc):
        tables = []
        for idx, (element, _) in enumerate(doc.iterate_items()):
            if isinstance(element, TableItem):
                try:
                    df = element.export_to_dataframe(doc)
                    if df is not None and len(df) > 0:
                        page_no = element.prov[0].page_no + 1 if element.prov else None
                        tables.append({
                            'table_markdown': df.to_markdown(index=False),
                            'table_json': df.to_dict(orient='records'),
                            'summary': '',
                            'metadata': {
                                'page_number': page_no,
                                'row_count': len(df),
                                'column_count': len(df.columns),
                                'table_index': idx
                            }
                        })
                except Exception as e:
                    logger.warning(f"Table {idx} failed: {e}")
        return tables