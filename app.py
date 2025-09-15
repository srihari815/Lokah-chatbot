import os
import datetime
import re
import time
from dotenv import load_dotenv
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_community.utilities import GoogleSerperAPIWrapper
import nest_asyncio

# Apply nest_asyncio to allow running async functions in a sync environment
nest_asyncio.apply()

# --- Simple and Robust Knowledge Base Tool (No Embeddings!) ---
def create_knowledge_base_tool():
    """
    Creates a tool that searches the knowledge base using simple text matching.
    This avoids the Google Embedding API quota issues completely.
    """
    try:
        file_path = "knowledge.txt"
        with open(file_path, "r", encoding="utf-8") as f:
            knowledge_base_text = f.read()
        
        # Split into lines or sections for simpler searching
        knowledge_lines = [line.strip() for line in knowledge_base_text.split('.') if line.strip()]
        
        def simple_knowledge_search(query):
            """Searches the knowledge base for lines that contain keywords from the query."""
            query_keywords = set(query.lower().split())
            relevant_info = []
            
            for line in knowledge_lines:
                line_lower = line.lower()
                # Basic relevance: count how many query words are in the line
                score = sum(1 for keyword in query_keywords if keyword in line_lower)
                if score > 0:
                    relevant_info.append(f"- {line}")
            
            if relevant_info:
                # Return the top 3 most relevant lines to avoid context overflow
                result = "Here is what I know from my knowledge base:\n" + "\n".join(relevant_info[:3])
                return result
            else:
                return "I couldn't find any specific information about that in my knowledge base."
        
        kb_tool = Tool(
            name="knowledge_base_search",
            description="MUST be used for any questions about 'Lokah', its creator 'Sri Hari and powered by Google Gemini', its purpose, or its identity. This tool searches a local knowledge base.",
            func=simple_knowledge_search,
        )
        return kb_tool
        
    except FileNotFoundError:
        st.warning("The 'knowledge.txt' file was not found. The Knowledge base tool will not be available.")
        return None
    except Exception as e:
        st.error(f"Failed to initialize knowledge base: {str(e)}")
        return None

# --- Agent and Tools Initialization (cached) ---
@st.cache_resource
def initialize_agent_executor():
    """
    Initializes the LangChain agent and tools.
    This function is run only once when the Streamlit app starts.
    """
    load_dotenv()
    google_api_key = os.getenv("OPENAPI_KEY")
    serper_api_key = os.getenv("SERPER_API_KEY")

    if not google_api_key:
        st.error("Google API key not found. Please set OPENAPI_KEY as an environment variable.")
        return None
    if not serper_api_key:
        st.warning("Serper API key not found. Internet search will be disabled.")

    # LLM and Embeddings (LLM is still used for generation, just not embeddings)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", 
        temperature=0.7,
        google_api_key=google_api_key,
        request_timeout=120,
        max_retries=2,
    )

    # Initialize tools list
    tools = []

    # 1. Add the new simple knowledge base tool
    kb_tool = create_knowledge_base_tool()
    if kb_tool:
        tools.append(kb_tool)
        st.sidebar.success("✅ Knowledge Base Tool Loaded")

    # 2. Internet Search Tool
    if serper_api_key:
        try:
            search = GoogleSerperAPIWrapper()
            def search_with_timeout(q):
                try:
                    return search.run(q)
                except Exception as e:
                    return f"Search error: {str(e)}"

            serper_tool = Tool(
                name="internet_search",
                description="Searches the internet for real-time information, news, and topics not covered in the knowledge base. Use this for any general questions not related to Lokah or Sri Hari.",
                func=search_with_timeout,
            )
            tools.append(serper_tool)
            st.sidebar.success("✅ Internet Search Tool Loaded")
        except Exception as e:
            st.warning(f"Error initializing search tool: {str(e)}")
    else:
        st.warning("Internet search is disabled due to missing Serper API key.")

    # 3. Time Tool
    def get_current_time_func(_) -> str:
        return datetime.datetime.now().strftime("%A, %B %d, %Y %I:%M %p")

    time_tool = Tool(
        name="get_current_time",
        description="Returns the current date and time. Use for any questions about the current time or date.",
        func=get_current_time_func,
    )
    tools.append(time_tool)
    st.sidebar.success("✅ Time Tool Loaded")

    # Create agent only if we have tools
    if not tools:
        st.error("No tools available. The chatbot cannot function without at least one tool.")
        return None

    try:
        agent_prompt = hub.pull("hwchase17/react-chat")
        agent = create_react_agent(llm, tools, agent_prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_execution_time=60,
            max_iterations=6,
            early_stopping_method="force"
        )
        st.sidebar.success("✅ Agent Initialized")
        return agent_executor
    except Exception as e:
        st.error(f"Error creating agent: {str(e)}")
        return None

# --- Streamlit UI and Interaction Logic ---
st.title("Lokah Chatbot")
st.markdown("A helpful AI assistant powered by Google Gemini, Langchain, and a local knowledge base.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I'm Lokah. I can answer questions about myself, search the web, and tell you the current time. How can I help you?"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Type your message here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent_executor = initialize_agent_executor()
    if agent_executor is None:
        with st.chat_message("assistant"):
            st.error("The chatbot is not initialized. Please check API keys and file paths.")
        st.stop()

    langchain_chat_history = []
    for message in st.session_state.messages:
        if message["role"] == "user":
            langchain_chat_history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            langchain_chat_history.append(AIMessage(content=message["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent_executor.invoke({
                    "input": prompt,
                    "chat_history": langchain_chat_history
                })
                assistant_response = response.get("output", "I'm not sure how to respond to that.")
            except Exception as e:
                assistant_response = f"Sorry, I encountered an error: {str(e)}"
        
        st.markdown(assistant_response)
        st.session_state.messages.append({"role": "assistant", "content": assistant_response})

if st.sidebar.button("Clear Conversation"):
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I'm Lokah. I can answer questions about myself, search the web, and tell you the current time. How can I help you?"}]
    st.rerun()

st.sidebar.markdown("### Conversation Info")
st.sidebar.info(f"Total messages: {len(st.session_state.messages)}")

st.sidebar.markdown("### Troubleshooting Tips")
st.sidebar.info("""- If responses are slow, try shorter questions
- Check your internet connection
- Complex questions may take longer to process
- Uses simple text search for knowledge base (no embedding API)""") 