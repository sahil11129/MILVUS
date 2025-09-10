from pymilvus import connections
from pymilvus import utility
from pymilvus import FieldSchema
from pymilvus import CollectionSchema
from pymilvus import DataType
from pymilvus import Collection
import numpy as np
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from ibm_watsonx_ai.foundation_models import Embeddings
from dotenv import load_dotenv # python-dotenv


# Load .env file
load_dotenv()


# # Connect to Milvus
# print("Start connecting to Milvus...")
# connections.connect(
#     alias="default",
#     host=os.getenv("MILVUS_HOST"),
#     port=os.getenv("MILVUS_PORT"),
#     secure=True,
#     user=os.getenv("MILVUS_USER"),
#     password=os.getenv("MILVUS_PASSWORD")
# )


WXD_MILVUS_HOST = os.getenv("MILVUS_HOST")
WXD_MILVUS_PORT = os.getenv("MILVUS_PORT")
WXD_MILVUS_URI = f"https://{WXD_MILVUS_HOST}:{WXD_MILVUS_PORT}"
WXD_MILVUS_USER = os.getenv("MILVUS_USER")
WXD_MILVUS_PASSWORD =os.getenv("MILVUS_PASSWORD")

connections.connect(uri=WXD_MILVUS_URI, token=f"{WXD_MILVUS_USER}:{WXD_MILVUS_PASSWORD}")
print("Connection successful")

collection_name = "ViniDoc"


# Check if collection exists
has = utility.has_collection(collection_name)
print(f"Does collection '{collection_name}' exist? {has}")


# Create collection if it does not exist
if not has:
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768),  
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000)
    ]
    schema = CollectionSchema(fields, description="product documents")
    collection = Collection(name=collection_name, schema=schema)
    print(f"Created collection '{collection_name}'")
else:
    collection = Collection(name=collection_name)
    print(f"Loaded existing collection '{collection_name}'")


# collection.num_entities

## set embedding dim 
# If you use OpenAI text-embedding-ada-002, the vector dimension is 1536.
# If you use IBM watsonx.ai retriever model (ibm/slate-125m-english-rtrvr), the embedding size is typically 768.
# If you use sentence-transformers models, it can be 384, 512, 768, 1024, depending on the model.


# Extract Text from PDF

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

Doc_Name = "cceleron_NAS_A100-ProductSpecs_v2.pdf"

text = extract_text_from_pdf(Doc_Name)

#print(text)


#Chunk Text

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_text(text)



# Create Embeddings using watsonx.ai


embed_model = Embeddings(
    model_id = "ibm/slate-125m-english-rtrvr",
    project_id = os.getenv('WATSONX_PROJECTID'),
    api_key = os.getenv('WATSONX_APIKEY'),
    url = os.getenv('WATSONX_URL')
)

embeddings = [embed_model.embed(chunk) for chunk in chunks]


# Insert embeddings
insert_data = [ 
    embeddings,
    chunks
]
collection.insert(insert_data)


# collection.num_entities



# ##Test

# query = "What are the supported network speeds?"
# query = "How many controllers are present in C100?"

# query_embedding = embed_model.embed(query)

# results = collection.search(
#     data=[query_embedding],
#     anns_field="embedding",
#     param={"metric_type": "IP", "params": {"nprobe": 10}},
#     limit=3,
#     output_fields=["text"]
# )

# context = " ".join([hit.entity.get("text") for hit in results[0]])

# print(context)
