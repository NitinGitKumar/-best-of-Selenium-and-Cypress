import streamlit as st
import oracledb
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import OracleVS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
import config

st.title("Oracle Cloud RAG Chatbot")

# --- Database Connection ---
@st.cache_resource
def get_db_connection():
    try:
        return oracledb.connect(
            user=config.DB_USER,
            password=config.DB_PASS,
            dsn=config.DB_DSN
        )
    except Exception as e:
        return None

conn = get_db_connection()
if not conn:
    st.error("Failed to connect to Oracle Database. Check your configuration.")
    st.stop()

# --- Initialize Models ---
# Purely local execution using Ollama
llm = Ollama(model=config.CHAT_MODEL)
embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)

# --- Initialize Vector Store & Retriever ---
retriever = None
try:
    vector_store = OracleVS(
        client=conn,
        embedding_function=embeddings,
        table_name="KNOWLEDGE_BASE"
    )
    retriever = vector_store.as_retriever()
except Exception as e:
    st.error(f"Failed to initialize OracleVS: {e}")
    st.stop()

# --- Memory ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

# --- Chain ---
# ConversationalRetrievalChain handles the chat history and follow-up questions
if retriever:
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=st.session_state.memory
    )
else:
    st.error("Retriever could not be initialized.")
    st.stop()

# --- Chat Interface ---
# Display historical messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if prompt := st.chat_input("Ask a question about your documents..."):

    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = chain.invoke({"question": prompt})
                answer = response.get("answer", "I couldn't generate an answer.")

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"An error occurred: {e}")
