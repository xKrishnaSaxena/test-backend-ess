import os
from langchain_milvus  import Milvus
from dotenv import load_dotenv
from config.embedding_config import embedding
from config.logging_config import logger
load_dotenv()
ZILLIZ_CLOUD_URI = os.getenv("ZILLIZ_CLOUD_URI")
ZILLIZ_CLOUD_TOKEN = os.getenv("ZILLIZ_CLOUD_API_KEY")

def get_vector_store(language: str) -> Milvus:
    collection_name = "payroll_collection_googleV2" if language.lower() == "ar" else "payroll_collection_googleV2" #temporary
    logger.info(f"Initializing vector store with collection name: {collection_name}") 
    return Milvus(
        embedding_function=embedding,
        collection_name=collection_name,
        connection_args={
            "uri": ZILLIZ_CLOUD_URI,
            "token": ZILLIZ_CLOUD_TOKEN,
            "secure": True
        }
    )