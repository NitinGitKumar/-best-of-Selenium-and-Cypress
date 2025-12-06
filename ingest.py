import oci
import os
import oracledb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import OracleVS
import config

def download_from_bucket():
    """
    Downloads the PDF file from OCI Object Storage.
    """
    print(f"Attempting to download {config.FILE_NAME} from bucket {config.BUCKET_NAME}...")

    # Auth Strategy: Attempt to use oci.config.from_file() (default)
    # To support Instance Principals (for running on VM), use:
    # signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
    # config = {}
    # client = oci.object_storage.ObjectStorageClient(config=config, signer=signer)

    try:
        oci_config = oci.config.from_file()
        object_storage = oci.object_storage.ObjectStorageClient(oci_config)
    except Exception as e:
        print(f"Warning: Could not load OCI config from file ({e}).")
        print("If running on OCI Compute, consider using Instance Principals (see comments in code).")
        return None

    destination_path = "./data.pdf"

    try:
        get_obj = object_storage.get_object(config.NAMESPACE, config.BUCKET_NAME, config.FILE_NAME)
        with open(destination_path, 'wb') as f:
            for chunk in get_obj.data.raw.stream(1024 * 1024, decode_content=False):
                f.write(chunk)
        print(f"Downloaded to {destination_path}")
        return destination_path
    except Exception as e:
        print(f"Error downloading file: {e}")
        return None

def ingest_data(file_path):
    """
    Vectorizes the PDF and stores it in Oracle Vector Database.
    """
    if not file_path or not os.path.exists(file_path):
        print("File not found.")
        return

    # Step B: Vectorize
    print("Loading PDF...")
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)
    print(f"Prepared {len(texts)} chunks.")

    print(f"Initializing Embeddings ({config.EMBED_MODEL})...")
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)

    # Step C: Store
    print("Connecting to Oracle DB in Thin Mode...")
    try:
        conn = oracledb.connect(
            user=config.DB_USER,
            password=config.DB_PASS,
            dsn=config.DB_DSN
        )

        print("Ingesting into table KNOWLEDGE_BASE...")
        OracleVS.from_documents(
            documents=texts,
            embedding=embeddings,
            client=conn,
            table_name="KNOWLEDGE_BASE"
        )
        print("Ingestion complete!")
        conn.close()

    except Exception as e:
        print(f"Error during ingestion: {e}")

if __name__ == "__main__":
    local_pdf = download_from_bucket()
    if local_pdf:
        ingest_data(local_pdf)
