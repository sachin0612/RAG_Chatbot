from pathlib import Path
from groq import Groq
import base64
import time
import logging
from config import VISION_MODEL, API_DELAY

# === CONFIG ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMProcessor: 
    def __init__(self, api_key, model=VISION_MODEL):
        self.client = Groq(api_key=api_key)
        self.model = model
    
    @staticmethod
    def image_to_base64(image_path):
        """Convert image to base64"""
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    
    def generate_image_description(self, image_path, metadata=None):
        """Generate detailed image description"""
        image_path = Path(image_path)
        if not image_path.exists():
            return "Error: Image not found!"
        extension = image_path.suffix.lower()
        
        media_type_map = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
        }
        media_type = media_type_map.get(extension, 'image/png')
        
        base64_image = self.image_to_base64(image_path)
        
        # Build context-aware prompt
        context = ""
        if metadata:
            if metadata.get('page_number'):
                context += f"This image is from page {metadata['page_number']}. "
            if metadata.get('original_caption'):
                context += f"Caption: '{metadata['original_caption']}'. "
        
        prompt = f"""{context}

Provide a comprehensive description of this image for semantic search. Include:

1. **Type**: What kind of image (diagram, chart, screenshot, photo, etc.)
2. **Content**: Main elements, components, or subjects
3. **Details**: Visible text, labels, numbers, annotations
4. **Purpose**: What information this conveys
5. **Technical**: Symbols, arrows, connections, data representations

Be specific and thorough for accurate retrieval."""
        
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}"
                            }
                        }
                    ]
                }],
                temperature=0.3,
                max_completion_tokens=1024
            )
            
            return completion.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating description for {image_path.name}: {e}")
            return ""
    
    def generate_table_summary(self, table_markdown, metadata=None):
        """Generate table summary"""
        context = ""
        if metadata and metadata.get('page_number'):
            context = f"This table is from page {metadata['page_number']}. "
        
        prompt = f"""{context}

Analyze this table and provide a concise summary:

{table_markdown}

Include:
1. What data this table contains
2. Key columns and their purpose
3. Notable patterns, trends, or insights
4. How this table might be used

Keep it concise but informative for search."""
        
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": prompt
                }],
                temperature=0.3,
                max_completion_tokens=512
            )
            
            return completion.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating table summary: {e}")
            return ""
    
    def process_images_batch(self, images_data, delay=API_DELAY):
        """Process multiple images with rate limiting"""
        logger.info(f"\nGenerating descriptions for {len(images_data)} images...")
        
        for idx, image in enumerate(images_data):
            logger.info(f"  [{idx+1}/{len(images_data)}] {Path(image['image_path']).name}")
            
            description = self.generate_image_description(
                image['image_path'],
                image['metadata']
            )
            image['description'] = description
            
            if idx < len(images_data) - 1:
                time.sleep(delay)
        
        logger.info("✓ Image descriptions complete")
        return images_data
    
    def process_tables_batch(self, tables_data, delay=API_DELAY):
        """Process multiple tables with rate limiting"""
        logger.info(f"\nGenerating summaries for {len(tables_data)} tables...")
        
        for idx, table in enumerate(tables_data):
            logger.info(f"  [{idx+1}/{len(tables_data)}] Table {idx+1}")
            
            summary = self.generate_table_summary(
                table['table_markdown'],
                table['metadata']
            )
            table['summary'] = summary
            
            if idx < len(tables_data) - 1:
                time.sleep(delay)
        
        logger.info("✓ Table summaries complete")
        return tables_data