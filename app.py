import streamlit as st
import torch
import xarray as xr
from datetime import datetime
from dateutil.parser import parse as parse_date
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from geopy.geocoders import Nominatim

from langchain_community.llms import HuggingFacePipeline
from langchain_core.tools import tool
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(page_title="🌦 Weather Chatbot")

# ----------------------------
# Load NetCDF Dataset
# ----------------------------
ds = xr.open_dataset("gdas.20180601.nc")  # Update path if needed

# ----------------------------
# Load Mistral-7B-Instruct Model (Quantized Safe Loading)
# ----------------------------
@st.cache_resource
def load_mistral():
    model_id = "mistralai/Mistral-7B-Instruct-v0.2"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes as bnb

        bnb_config = BitsAndBytesConfig(load_in_4bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        print("✅ Loaded Mistral in 4-bit mode with bitsandbytes")
    except Exception as e:
        print(f"⚠️ 4-bit load failed, falling back to fp16. Reason: {e}")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
        temperature=0.7,
        do_sample=False,
        top_k=20,
        top_p=0.8,
    )
    return HuggingFacePipeline(pipeline=pipe)


llm = load_mistral()

# ----------------------------
# Weather Tool
# ----------------------------
@tool
def get_weather(input: str) -> str:
    """
    Get temperature and precipitation for a city and optional date.
    Format: "<city>" or "<city>, <YYYY-MM-DD>"
    """
    try:
        parts = input.split(",")
        city = parts[0].strip()
        date = parts[1].strip() if len(parts) > 1 else None

        geolocator = Nominatim(user_agent="weather_bot")
        loc = geolocator.geocode(city)
        if not loc:
            return f"City '{city}' not found."

        lat, lon = loc.latitude, loc.longitude
        selected_time = parse_date(date) if date else datetime.utcnow()

        nearest_lat = ds.latitude.sel(latitude=lat, method="nearest")
        nearest_lon = ds.longitude.sel(longitude=lon, method="nearest")
        nearest_time = ds.time.sel(time=selected_time, method="nearest")
        forecast = ds.sel(latitude=nearest_lat, longitude=nearest_lon, time=nearest_time)

        temp_k = float(forecast["TMP_surface"].values)
        temp_c = temp_k - 273.15

        try:
            prate = float(forecast["PRATE_surface"].values) * 3600  # mm/hr
        except:
            prate = 0.0

        torch.cuda.empty_cache()

        return (
            f"The temperature in {city.title()} on {str(nearest_time.values)[:10]} "
            f"was {round(temp_c, 2)}°C with approx. {round(prate, 2)} mm/hr precipitation."
        )
    except Exception as e:
        torch.cuda.empty_cache()
        return f"Error: {e}"


# ----------------------------
# LangChain Agent with Memory
# ----------------------------
tools = [get_weather]

# Conversation memory (remembers full chat)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,  # conversational agent type
    verbose=False,
    handle_parsing_errors=True,
    memory=memory,
)

# ----------------------------
# Streamlit Chat UI (ChatGPT style with memory)
# ----------------------------
st.title("🌦 Weather Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display past chat messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if query := st.chat_input("Ask about the weather..."):
    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": query})

    # Show user message
    with st.chat_message("user"):
        st.markdown(query)

    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = agent.invoke({"input": query})
                final_answer = result.get("output", "⚠️ No response from agent.")
            except Exception as e:
                final_answer = f"Error: {e}"
            finally:
                torch.cuda.empty_cache()
            st.markdown(final_answer)

    # Save assistant response
    st.session_state.chat_history.append({"role": "assistant", "content": final_answer})